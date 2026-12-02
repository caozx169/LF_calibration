# Post-Refactor Repository Code & Reference Graph (`D:\BBNC\LF_calibration_v2_refactor`)

Generated from the live post-Commit-7 Git tree (`3320170`) across `scripts/`, `lf_common/`, `tests/`, and `archive/` (including the 15+1 `12/01-02` scripts merged at `cf13d31`, refactored in `62f783e`, and Stage 2 remediated in `3320170`).

## 1. Inventory Summary

- **Total tracked files in scope**: **550** (`scripts/`: 227, `lf_common/`: 8, `tests/`: 18, `archive/`: 297)
- **12/01-02 retained scripts in `scripts/tools/`**: **16** (`15 .py + 1 .html`)
- **`scripts/launchers/`**: **0** (`preprocess_checkforcalib_1222.py` deleted; `process_real_1222.py` and `__init__.py` moved to `archive/scripts_202610_legacy_launchers/`)

| Root / Subdir :: Classification | Count |
|---|---:|
| `archive/.::ARCHIVED_LEGACY` | 1 |
| `archive/bad_pixel_and_defect_review::ARCHIVED_LEGACY` | 28 |
| `archive/calibration_validation_misc::ARCHIVED_LEGACY` | 16 |
| `archive/center_lattice_raw_calib::ARCHIVED_LEGACY` | 19 |
| `archive/checkerboard_matlab_checks::ARCHIVED_LEGACY` | 14 |
| `archive/cra_simulation::ARCHIVED_LEGACY` | 2 |
| `archive/debug_probes_202605::ARCHIVED_LEGACY` | 14 |
| `archive/diagnostics_202605::ARCHIVED_LEGACY` | 1 |
| `archive/experiments_202605::ARCHIVED_LEGACY` | 7 |
| `archive/field_disparity_analysis::ARCHIVED_LEGACY` | 18 |
| `archive/inspection_utilities::ARCHIVED_LEGACY` | 4 |
| `archive/misc_probe_tools::ARCHIVED_LEGACY` | 11 |
| `archive/mla13_reanalysis_20261022::ARCHIVED_LEGACY` | 25 |
| `archive/optical_checkerboard_simulation::ARCHIVED_LEGACY` | 6 |
| `archive/pointboard_probe::ARCHIVED_LEGACY` | 20 |
| `archive/remap_preprocess::ARCHIVED_LEGACY` | 12 |
| `archive/scripts_202610_audits::ARCHIVED_LEGACY` | 10 |
| `archive/scripts_202610_circle_v5::ARCHIVED_LEGACY` | 42 |
| `archive/scripts_202610_legacy_launchers::ARCHIVED_LEGACY` | 2 |
| `archive/scripts_202610_mars65_w01::ARCHIVED_LEGACY` | 1 |
| `archive/scripts_202610_mer3_7x7::ARCHIVED_LEGACY` | 22 |
| `archive/scripts_202611_13x13_mle_precursors::ARCHIVED_LEGACY` | 7 |
| `archive/scripts_202611_20250802::ARCHIVED_LEGACY` | 10 |
| `archive/white_balance::ARCHIVED_LEGACY` | 5 |
| `lf_common/.::SHARED_CORE` | 6 |
| `lf_common/static::SHARED_CORE` | 2 |
| `scripts/.::ACTIVE_KEEP` | 1 |
| `scripts/calibration_validation::ACTIVE_VALIDATION` | 165 |
| `scripts/hooks::ACTIVE_HOOK` | 1 |
| `scripts/maintenance::ACTIVE_MAINTENANCE` | 6 |
| `scripts/tools::ACTIVE_1201_1202` | 16 |
| `scripts/tools::ACTIVE_TOOL` | 38 |
| `tests/.::AUTOMATED_TEST` | 18 |

## 2. Shared Core (`lf_common/`) Inbound Dependency Graph

All active viewers and hardware capture tools in `scripts/tools/` and unit/regression suites in `tests/` depend on `lf_common/{camera,circle_target,rig,viewer,io}`:

| Caller | `lf_common` Target | Import Detail |
|---|---|---|
| `scripts/tools/b1_9x9_ranging_viewer.py` | `lf_common/camera.py` | `from lf_common.camera import CameraBackend, CameraStreamWorker, MockCameraBackend` |
| `scripts/tools/b1_9x9_ranging_viewer.py` | `lf_common/io.py` | `from lf_common.io import write_capture_note, write_json_atomic` |
| `scripts/tools/b1_9x9_ranging_viewer.py` | `lf_common/viewer.py` | `from lf_common.viewer import ThreadingHTTPServer, create_viewer_server, encode_jpg, send_bytes` |
| `scripts/tools/calibrate_rig_limits.py` | `lf_common/camera.py` | `from lf_common.camera import CameraBackend, DahengCameraBackend, configure_mars_mono12, resolve_mars_serial` |
| `scripts/tools/calibrate_rig_limits.py` | `lf_common/io.py` | `from lf_common.io import macro_upright, write_json_atomic` |
| `scripts/tools/calibrate_rig_limits.py` | `lf_common/rig.py` | `from lf_common.rig import CFG_PATH, DLL_PATH, EAFBackend, EAF_ERROR_MSG` |
| `scripts/tools/capture_board_scan.py` | `lf_common/camera.py` | `from lf_common.camera import resolve_mars_serial` |
| `scripts/tools/capture_board_scan.py` | `lf_common/io.py` | `from lf_common.io import write_capture_note, write_json_atomic` |
| `scripts/tools/capture_board_scan.py` | `lf_common/rig.py` | `from lf_common.rig import DualRigController` |
| `scripts/tools/capture_circle_exposure_sequence.py` | `lf_common/camera.py` | `from lf_common.camera import load_gxipy, restore_settings, snapshot_settings` |
| `scripts/tools/capture_circle_exposure_sequence.py` | `lf_common/circle_target.py` | `from lf_common.circle_target import TargetMeter, extract_views, locate_anywhere, read_mono8` |
| `scripts/tools/capture_circle_exposure_sequence.py` | `lf_common/io.py` | `from lf_common.io import write_json_atomic` |
| `scripts/tools/capture_circle_live_once.py` | `lf_common/camera.py` | `from lf_common.camera import load_gxipy, restore_settings, snapshot_settings` |
| `scripts/tools/capture_circle_live_once.py` | `lf_common/io.py` | `from lf_common.io import write_json_atomic` |
| `scripts/tools/capture_dark_and_leak_check.py` | `lf_common/camera.py` | `from lf_common.camera import CameraBackend, DahengCameraBackend, configure_mars_mono12, read_camera_temps` |
| `scripts/tools/capture_dark_and_leak_check.py` | `lf_common/io.py` | `from lf_common.io import compute_u16_histogram_stats, write_capture_note, write_json_atomic, write_tiff_u16_atomic` |
| `scripts/tools/capture_dark_and_leak_check.py` | `lf_common/rig.py` | `from lf_common.rig import read_motors_readonly` |
| `scripts/tools/capture_fov_lidar.py` | `lf_common/camera.py` | `from lf_common.camera import resolve_mars_serial` |
| `scripts/tools/capture_fov_lidar.py` | `lf_common/io.py` | `from lf_common.io import write_json_atomic` |
| `scripts/tools/capture_fov_lidar.py` | `lf_common/rig.py` | `from lf_common.rig import DualRigController` |
| `scripts/tools/capture_galaxy_exposure_stack.py` | `lf_common/camera.py` | `from lf_common.camera import load_gxipy, restore_settings, scalar_value, snapshot_settings` |
| `scripts/tools/capture_galaxy_exposure_stack.py` | `lf_common/io.py` | `from lf_common.io import write_json_atomic` |
| `scripts/tools/capture_mer3_white_timeseries.py` | `lf_common/camera.py` | `from lf_common.camera import _DLL_DIR_HANDLES, load_gxipy, scalar_value` |
| `scripts/tools/capture_mer3_white_timeseries.py` | `lf_common/io.py` | `from lf_common.io import compute_u8_raw_stats, write_json_atomic` |
| `scripts/tools/capture_pupil_cards.py` | `lf_common/camera.py` | `from lf_common.camera import CameraBackend, DahengCameraBackend, configure_mars_mono12, read_camera_temps` |
| `scripts/tools/capture_pupil_cards.py` | `lf_common/io.py` | `from lf_common.io import compute_u16_histogram_stats, write_capture_note, write_json_atomic, write_tiff_u16_atomic` |
| `scripts/tools/capture_pupil_cards.py` | `lf_common/rig.py` | `from lf_common.rig import read_motors_readonly` |
| `scripts/tools/capture_pupil_edge_sweep.py` | `lf_common/camera.py` | `from lf_common.camera import CameraBackend, DahengCameraBackend, configure_mars_mono12, read_camera_temps` |
| `scripts/tools/capture_pupil_edge_sweep.py` | `lf_common/io.py` | `from lf_common.io import macro_upright, write_capture_note, write_json_atomic, write_tiff_u16_atomic` |
| `scripts/tools/capture_pupil_edge_sweep.py` | `lf_common/rig.py` | `from lf_common.rig import DualRigController` |
| `scripts/tools/capture_rgb_pupil_white.py` | `lf_common/camera.py` | `from lf_common.camera import CameraBackend, DahengCameraBackend, configure_mars_mono12, read_camera_temps` |
| `scripts/tools/capture_rgb_pupil_white.py` | `lf_common/io.py` | `from lf_common.io import compute_u16_histogram_stats, write_capture_note, write_json_atomic, write_tiff_u16_atomic` |
| `scripts/tools/capture_rgb_pupil_white.py` | `lf_common/rig.py` | `from lf_common.rig import read_motors_readonly` |
| `scripts/tools/capture_white_matrix.py` | `lf_common/camera.py` | `from lf_common.camera import _select_device_from_list, configure_mars_mono12, load_gxipy, read_camera_temps` |
| `scripts/tools/capture_white_matrix.py` | `lf_common/io.py` | `from lf_common.io import compute_u16_histogram_stats, macro_upright, write_capture_note, write_json_atomic` |
| `scripts/tools/capture_white_matrix.py` | `lf_common/rig.py` | `from lf_common.rig import DualRigController` |
| `scripts/tools/circle_depth_viewer.py` | `lf_common/camera.py` | `from lf_common.camera import load_gxipy, restore_settings, snapshot_settings` |
| `scripts/tools/circle_depth_viewer.py` | `lf_common/circle_target.py` | `from lf_common.circle_target import TargetMeter, read_mono8` |
| `scripts/tools/circle_depth_viewer.py` | `lf_common/io.py` | `from lf_common.io import write_json_atomic` |
| `scripts/tools/circle_depth_viewer.py` | `lf_common/viewer.py` | `from lf_common.viewer import encode_jpg` |
| `scripts/tools/fit_b1_9x9_calib.py` | `lf_common/io.py` | `from lf_common.io import write_json_atomic` |
| `scripts/tools/fov_lidar_viewer.py` | `lf_common/camera.py` | `from lf_common.camera import CameraBackend, CameraStreamWorker, resolve_mars_serial` |
| `scripts/tools/fov_lidar_viewer.py` | `lf_common/io.py` | `from lf_common.io import write_json_atomic` |
| `scripts/tools/fov_lidar_viewer.py` | `lf_common/rig.py` | `from lf_common.rig import DualRigController` |
| `scripts/tools/fov_lidar_viewer.py` | `lf_common/viewer.py` | `from lf_common.viewer import ThreadingHTTPServer, create_viewer_server, encode_jpg, send_html` |
| `scripts/tools/lf_fast_station_viewer.py` | `lf_common/io.py` | `from lf_common.io import write_capture_note, write_json_atomic, write_tiff_u16_atomic` |
| `scripts/tools/lf_fast_station_viewer.py` | `lf_common/rig.py` | `from lf_common.rig import read_motors_readonly` |
| `scripts/tools/lf_fast_station_viewer.py` | `lf_common/viewer.py` | `from lf_common.viewer import ThreadingHTTPServer, create_viewer_server, encode_jpg, make_placeholder_jpg` |
| `scripts/tools/lf_lidar_viewer.py` | `lf_common/camera.py` | `from lf_common.camera import BurstRequest, CameraBackend, CameraStreamWorker` |
| `scripts/tools/lf_lidar_viewer.py` | `lf_common/io.py` | `from lf_common.io import compute_exact_u16_stats, write_tiff_u16` |
| `scripts/tools/lf_lidar_viewer.py` | `lf_common/rig.py` | `from lf_common.rig import read_motors_readonly` |
| `scripts/tools/lf_lidar_viewer.py` | `lf_common/viewer.py` | `from lf_common.viewer import ThreadingHTTPServer, create_viewer_server, encode_jpg, make_placeholder_jpg` |
| `scripts/tools/lf_turbulence_core.py` | `lf_common/io.py` | `from lf_common.io import write_tiff_u16_atomic` |
| `scripts/tools/lf_turbulence_viewer.py` | `lf_common/camera.py` | `from lf_common.camera import CameraBackend, DahengCameraBackend, configure_mars_mono12, read_camera_temps` |
| `scripts/tools/lf_turbulence_viewer.py` | `lf_common/io.py` | `from lf_common.io import write_capture_note, write_json_atomic` |
| `scripts/tools/lf_turbulence_viewer.py` | `lf_common/rig.py` | `from lf_common.rig import read_motors_readonly` |
| `scripts/tools/lf_turbulence_viewer.py` | `lf_common/viewer.py` | `from lf_common.viewer import ThreadingHTTPServer, create_viewer_server, encode_jpg, make_placeholder_jpg` |
| `scripts/tools/mars_white_timeseries_viewer.py` | `lf_common/camera.py` | `from lf_common.camera import CameraBackend, CameraStreamWorker, MockCameraBackend, read_camera_temps` |
| `scripts/tools/mars_white_timeseries_viewer.py` | `lf_common/io.py` | `from lf_common.io import compute_exact_u16_stats, write_json_atomic, write_tiff_u16_atomic` |
| `scripts/tools/mars_white_timeseries_viewer.py` | `lf_common/rig.py` | `from lf_common.rig import read_motors_readonly` |
| `scripts/tools/mars_white_timeseries_viewer.py` | `lf_common/viewer.py` | `from lf_common.viewer import ThreadingHTTPServer, create_viewer_server, encode_jpg, make_placeholder_jpg` |
| `scripts/tools/pupil_cards_viewer.py` | `lf_common/camera.py` | `from lf_common.camera import CameraBackend, CameraStreamWorker, MockCameraBackend, read_camera_temps` |
| `scripts/tools/pupil_cards_viewer.py` | `lf_common/io.py` | `from lf_common.io import compute_u16_histogram_stats, write_capture_note, write_json_atomic, write_tiff_u16_atomic` |
| `scripts/tools/pupil_cards_viewer.py` | `lf_common/rig.py` | `from lf_common.rig import read_motors_readonly` |
| `scripts/tools/pupil_cards_viewer.py` | `lf_common/viewer.py` | `from lf_common.viewer import ThreadingHTTPServer, create_viewer_server, encode_jpg, make_placeholder_jpg` |
| `scripts/tools/rgb_pupil_viewer.py` | `lf_common/camera.py` | `from lf_common.camera import CameraBackend, CameraStreamWorker, MockCameraBackend` |
| `scripts/tools/rgb_pupil_viewer.py` | `lf_common/viewer.py` | `from lf_common.viewer import ThreadingHTTPServer, create_viewer_server, encode_jpg, make_placeholder_jpg` |
| `scripts/tools/rig_control.py` | `lf_common/rig.py` | `from lf_common.rig import CFG_PATH, DLL_PATH, EAF_ERROR_MSG, EAF_ID` |
| `tests/test_1201_1202_tools_smoke.py` | `lf_common/camera.py` | `from lf_common.camera import CameraStreamWorker, MockCameraBackend` |
| `tests/test_lf_common_camera.py` | `lf_common/camera.py` | `from lf_common.camera import CameraStreamWorker, GX_PIXEL_FORMAT_MONO12, MockCameraBackend, _select_device_from_list` |
| `tests/test_lf_common_io.py` | `lf_common/io.py` | `from lf_common.io import compute_exact_u16_stats, compute_u8_raw_stats, compute_u16_histogram_stats, macro_upright` |
| `tests/test_lf_common_rig.py` | `lf_common/rig.py` | `from lf_common.rig import DualRigController, MockEafBackend, RealRigHardware, ZwoEafDllBackend` |
| `tests/test_lf_common_viewer.py` | `lf_common/viewer.py` | `from lf_common.viewer import create_viewer_server, encode_jpg, make_placeholder_jpg, send_html` |
| `tests/test_migrated_tools_smoke.py` | `lf_common/camera.py` | `from lf_common.camera import CameraStreamWorker, DahengCameraBackend, MockCameraBackend, _read_gxipy_temps` |
| `tests/test_migrated_tools_smoke.py` | `lf_common/io.py` | `from lf_common.io import compute_u16_histogram_stats` |
| `tests/test_migrated_tools_smoke.py` | `lf_common/rig.py` | `from lf_common.rig import DualRigController, MockEafBackend` |
| `tests/test_migrated_tools_smoke.py` | `lf_common/viewer.py` | `from lf_common.viewer import parse_query_params` |

## 3. `scripts/tools/` Active Tools & `12/01-02` Script Cross-References

| Caller | `scripts/tools/` Target | Import Detail |
|---|---|---|
| `archive/scripts_202610_mars65_w01/analyze_mars65_aperture_white.py` | `scripts/tools/inspect_lf_white_raw.py` | `from scripts.tools.inspect_lf_white_raw import fundamental_vectors, phase_lattice, rectangular_centers` |
| `archive/scripts_202610_mer3_7x7/analyze_mer3_angular_mixing.py` | `scripts/tools/inspect_lf_checkerboard_trial.py` | `from scripts.tools.inspect_lf_checkerboard_trial import align_corner_order` |
| `archive/scripts_202610_mer3_7x7/analyze_mer3_angular_mixing.py` | `scripts/tools/inspect_mer3_checkerboard_batch.py` | `from scripts.tools.inspect_mer3_checkerboard_batch import canonical_grid, detect_known_board` |
| `archive/scripts_202610_mer3_7x7/analyze_mer3_aperture_series.py` | `scripts/tools/calibrate_mer3_centers_ideal.py` | `from scripts.tools.calibrate_mer3_centers_ideal import ideal_from_white` |
| `archive/scripts_202610_mer3_7x7/analyze_mer3_aperture_series.py` | `scripts/tools/decode_mer3_subaperture.py` | `from scripts.tools.decode_mer3_subaperture import extract_gray_views` |
| `archive/scripts_202610_mer3_7x7/analyze_mer3_current_checkerboards.py` | `scripts/tools/decode_mer3_subaperture.py` | `from scripts.tools.decode_mer3_subaperture import extract_gray_views, read_raw` |
| `archive/scripts_202610_mer3_7x7/analyze_mer3_current_checkerboards.py` | `scripts/tools/inspect_lf_checkerboard_trial.py` | `from scripts.tools.inspect_lf_checkerboard_trial import align_corner_order` |
| `archive/scripts_202610_mer3_7x7/analyze_mer3_current_checkerboards.py` | `scripts/tools/inspect_mer3_checkerboard_batch.py` | `from scripts.tools.inspect_mer3_checkerboard_batch import canonical_grid, detect_known_board, sensor_board_stats` |
| `archive/scripts_202610_mer3_7x7/analyze_mer3_current_checkerboards.py` | `scripts/tools/validate_mer3_centers_geometry.py` | `from scripts.tools.validate_mer3_centers_geometry import depth_fit` |
| `archive/scripts_202610_mer3_7x7/analyze_mer3_stopped_batch.py` | `scripts/tools/inspect_lf_checkerboard_trial.py` | `from scripts.tools.inspect_lf_checkerboard_trial import align_corner_order` |
| `archive/scripts_202610_mer3_7x7/analyze_mer3_stopped_batch.py` | `scripts/tools/inspect_mer3_assembly.py` | `from scripts.tools.inspect_mer3_assembly import green_view` |
| `archive/scripts_202610_mer3_7x7/analyze_mer3_stopped_batch.py` | `scripts/tools/inspect_mer3_checkerboard_batch.py` | `from scripts.tools.inspect_mer3_checkerboard_batch import canonical_grid, detect_known_board, sensor_board_stats` |
| `archive/scripts_202610_mer3_7x7/analyze_mer3_stopped_batch.py` | `scripts/tools/validate_mer3_centers_geometry.py` | `from scripts.tools.validate_mer3_centers_geometry import depth_fit` |
| `archive/scripts_202610_mer3_7x7/analyze_mer3_white_timeseries.py` | `scripts/tools/calibrate_mer3_centers_ideal.py` | `from scripts.tools.calibrate_mer3_centers_ideal import ideal_from_white` |
| `archive/scripts_202610_mer3_7x7/analyze_mer3_white_timeseries.py` | `scripts/tools/decode_mer3_subaperture.py` | `from scripts.tools.decode_mer3_subaperture import extract_gray_views` |
| `archive/scripts_202610_mer3_7x7/compare_mer3_white_centers.py` | `scripts/tools/validate_mer3_centers_geometry.py` | `from scripts.tools.validate_mer3_centers_geometry import balance_parities, centroid_control, displacement_stats, estimate_grid` |
| `archive/scripts_202610_mer3_7x7/diagnose_mer3_rounding_seam.py` | `scripts/tools/decode_mer3_subaperture.py` | `from scripts.tools.decode_mer3_subaperture import decode_native_view, display_rgb` |
| `archive/scripts_202610_mer3_7x7/inspect_mer3_foam_groups.py` | `scripts/tools/validate_mer3_centers_geometry.py` | `from scripts.tools.validate_mer3_centers_geometry import balance_parities, estimate_grid, displacement_stats` |
| `archive/scripts_202610_mer3_7x7/measure_mer3_fnumber_blur_growth.py` | `scripts/tools/inspect_lf_checkerboard_trial.py` | `from scripts.tools.inspect_lf_checkerboard_trial import align_corner_order` |
| `archive/scripts_202610_mer3_7x7/measure_mer3_fnumber_blur_growth.py` | `scripts/tools/inspect_mer3_checkerboard_batch.py` | `from scripts.tools.inspect_mer3_checkerboard_batch import canonical_grid, detect_known_board` |
| `docs/calibration/evidence/20261126_circle_lidar/benchmark_nonneural_p16.py` | `scripts/tools/lf_wide_angle_estimator.py` | `from lf_wide_angle_estimator import WideAngleDecoder, estimate_mv_edge_peak, estimate_mv_grad_sweep, eval_scalar_poly2_depth` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/calibrate_13x13_degradation_operator_as_run_for_v4_fits.py` | `scripts/tools/raw_domain_mle_core.py` | `import raw_domain_mle_core` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/calibrate_13x13_degradation_operator_before_profile_fix.py` | `scripts/tools/raw_domain_mle_core.py` | `import raw_domain_mle_core` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/check_exported_banks.py` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `import calibrate_13x13_degradation_operator` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/check_nrays.py` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `import calibrate_13x13_degradation_operator` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/check_pupil_scale_ray_sets.py` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `import calibrate_13x13_degradation_operator` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/check_synth_truth_rays.py` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `import calibrate_13x13_degradation_operator` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/check_white_reference.py` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `import calibrate_13x13_degradation_operator` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/diag_profile_update.py` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `import calibrate_13x13_degradation_operator` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/plot_fit_profiles.py` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `import calibrate_13x13_degradation_operator` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/probe_floor.py` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `import calibrate_13x13_degradation_operator` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/sens_32344_no_disc_sample_saturated.py` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `import calibrate_13x13_degradation_operator` |
| `docs/calibration/evidence/20261202_9x9_4f_roundtrip_drift_and_estimators/benchmark_new_estimators.py` | `scripts/tools/b1_9x9_core.py` | `import b1_9x9_core` |
| `scripts/tools/analyze_focus_zoom_scan_mp.py` | `scripts/tools/eval_4f_100m.py` | `from eval_4f_100m import _prep_norm_center_img, _refine_circle_2d, detect_circle_2d_multiscale, extract_lidar_target_120m` |
| `scripts/tools/analyze_focus_zoom_scan_mp.py` | `scripts/tools/lf_wide_angle_estimator.py` | `from lf_wide_angle_estimator import WideAngleDecoder, estimate_mv_edge_peak, get_lattice_unit_vectors, make_angular_offsets` |
| `scripts/tools/b1_9x9_ranging_viewer.py` | `scripts/tools/b1_9x9_core.py` | `import b1_9x9_core` |
| `scripts/tools/b1_9x9_ranging_viewer.py` | `scripts/tools/lf_lidar_viewer.py` | `import lf_lidar_viewer` |
| `scripts/tools/calibrate_13x13_degradation_operator.py` | `scripts/tools/raw_domain_mle_core.py` | `import raw_domain_mle_core` |
| `scripts/tools/calibrate_mer3_centers_ideal.py` | `scripts/tools/validate_mer3_centers_geometry.py` | `from scripts.tools.validate_mer3_centers_geometry import balance_parities, displacement_stats, estimate_grid` |
| `scripts/tools/capture_board_scan.py` | `scripts/tools/calibrate_rig_limits.py` | `import calibrate_rig_limits` |
| `scripts/tools/capture_board_scan.py` | `scripts/tools/capture_white_matrix.py` | `import capture_white_matrix` |
| `scripts/tools/capture_fov_lidar.py` | `scripts/tools/calibrate_rig_limits.py` | `import calibrate_rig_limits` |
| `scripts/tools/capture_fov_lidar.py` | `scripts/tools/capture_white_matrix.py` | `import capture_white_matrix` |
| `scripts/tools/capture_fov_lidar.py` | `scripts/tools/lf_lidar_viewer.py` | `import lf_lidar_viewer` |
| `scripts/tools/capture_pupil_edge_sweep.py` | `scripts/tools/calibrate_rig_limits.py` | `import calibrate_rig_limits` |
| `scripts/tools/diagnose_13x13_crosstalk.py` | `scripts/tools/eval_4f_100m.py` | `from eval_4f_100m import detect_circle_2d_multiscale, extract_lidar_target_120m` |
| `scripts/tools/diagnose_13x13_crosstalk.py` | `scripts/tools/lf_wide_angle_estimator.py` | `from lf_wide_angle_estimator import get_lattice_unit_vectors` |
| `scripts/tools/eval_4f_100m.py` | `scripts/tools/lf_wide_angle_estimator.py` | `from lf_wide_angle_estimator import WideAngleDecoder, estimate_mv_edge_peak, eval_scalar_poly2_depth, fit_scalar_poly2_model` |
| `scripts/tools/extract_100m_radial_esf.py` | `scripts/tools/lf_wide_angle_estimator.py` | `from lf_wide_angle_estimator import get_lattice_unit_vectors, make_angular_offsets` |
| `scripts/tools/fit_b1_9x9_calib.py` | `scripts/tools/b1_9x9_core.py` | `import b1_9x9_core` |
| `scripts/tools/fov_lidar_viewer.py` | `scripts/tools/calibrate_rig_limits.py` | `import calibrate_rig_limits` |
| `scripts/tools/fov_lidar_viewer.py` | `scripts/tools/capture_fov_lidar.py` | `import capture_fov_lidar` |
| `scripts/tools/fov_lidar_viewer.py` | `scripts/tools/capture_white_matrix.py` | `import capture_white_matrix` |
| `scripts/tools/fov_lidar_viewer.py` | `scripts/tools/lf_lidar_viewer.py` | `import lf_lidar_viewer` |
| `scripts/tools/inspect_mer3_assembly.py` | `scripts/tools/inspect_lf_checkerboard_trial.py` | `from scripts.tools.inspect_lf_checkerboard_trial import align_corner_order` |
| `scripts/tools/inspect_mer3_assembly.py` | `scripts/tools/inspect_mer3_checkerboard_batch.py` | `from scripts.tools.inspect_mer3_checkerboard_batch import canonical_grid, detect_known_board` |
| `scripts/tools/inspect_mer3_checkerboard_batch.py` | `scripts/tools/inspect_lf_checkerboard_trial.py` | `from scripts.tools.inspect_lf_checkerboard_trial import align_corner_order` |
| `scripts/tools/inspect_mer3_checkerboard_batch.py` | `scripts/tools/inspect_lf_view_quality.py` | `from scripts.tools.inspect_lf_view_quality import board_metrics` |
| `scripts/tools/inspect_mer3_checkerboard_batch.py` | `scripts/tools/render_lf_color_preview.py` | `from scripts.tools.render_lf_color_preview import decode_view, display_rgb` |
| `scripts/tools/lf_fast_station_viewer.py` | `scripts/tools/lf_lidar_viewer.py` | `import lf_lidar_viewer` |
| `scripts/tools/lf_fast_station_viewer.py` | `scripts/tools/lf_turbulence_core.py` | `import lf_turbulence_core` |
| `scripts/tools/lf_fast_station_viewer.py` | `scripts/tools/lf_turbulence_viewer.py` | `from lf_turbulence_viewer import DEFAULT_ASSETS, PREVIEW_H, PREVIEW_W, TurbulenceSourceWorker` |
| `scripts/tools/lf_turbulence_viewer.py` | `scripts/tools/lf_turbulence_core.py` | `import lf_turbulence_core` |
| `scripts/tools/rgb_pupil_viewer.py` | `scripts/tools/capture_rgb_pupil_white.py` | `import capture_rgb_pupil_white` |
| `scripts/tools/validate_mer3_centers_geometry.py` | `scripts/tools/inspect_lf_checkerboard_trial.py` | `from scripts.tools.inspect_lf_checkerboard_trial import align_corner_order` |
| `scripts/tools/validate_mer3_centers_geometry.py` | `scripts/tools/inspect_lf_white_raw.py` | `from scripts.tools.inspect_lf_white_raw import fundamental_vectors, phase_lattice` |
| `scripts/tools/validate_mer3_centers_geometry.py` | `scripts/tools/inspect_mer3_assembly.py` | `from scripts.tools.inspect_mer3_assembly import green_view` |
| `scripts/tools/validate_mer3_centers_geometry.py` | `scripts/tools/inspect_mer3_checkerboard_batch.py` | `from scripts.tools.inspect_mer3_checkerboard_batch import canonical_grid, detect_known_board` |
| `tests/test_1201_1202_tools_smoke.py` | `scripts/tools/b1_9x9_ranging_viewer.py` | `from scripts.tools import b1_9x9_ranging_viewer` |
| `tests/test_1201_1202_tools_smoke.py` | `scripts/tools/capture_dark_and_leak_check.py` | `from scripts.tools import capture_dark_and_leak_check` |
| `tests/test_1201_1202_tools_smoke.py` | `scripts/tools/capture_pupil_cards.py` | `from scripts.tools import capture_pupil_cards` |
| `tests/test_1201_1202_tools_smoke.py` | `scripts/tools/capture_rgb_pupil_white.py` | `from scripts.tools import capture_rgb_pupil_white` |
| `tests/test_1201_1202_tools_smoke.py` | `scripts/tools/lf_fast_station_viewer.py` | `from scripts.tools import lf_fast_station_viewer` |
| `tests/test_1201_1202_tools_smoke.py` | `scripts/tools/lf_turbulence_core.py` | `from scripts.tools import lf_turbulence_core` |
| `tests/test_1201_1202_tools_smoke.py` | `scripts/tools/lf_turbulence_viewer.py` | `from scripts.tools import lf_turbulence_viewer` |
| `tests/test_1201_1202_tools_smoke.py` | `scripts/tools/lf_turbulence_viewer.py` | `from scripts.tools.lf_turbulence_viewer import TurbulenceSourceWorker` |
| `tests/test_1201_1202_tools_smoke.py` | `scripts/tools/pupil_cards_viewer.py` | `from scripts.tools import pupil_cards_viewer` |
| `tests/test_1201_1202_tools_smoke.py` | `scripts/tools/rgb_pupil_viewer.py` | `from scripts.tools import rgb_pupil_viewer` |
| `tests/test_mer3_remap_adapter.py` | `scripts/tools/decode_mer3_subaperture.py` | `from scripts.tools.decode_mer3_subaperture import extract_gray_views` |
| `tests/test_mer3_white_timeseries_capture.py` | `scripts/tools/capture_mer3_white_timeseries.py` | `from scripts.tools import capture_mer3_white_timeseries` |
| `tests/test_migrated_tools_smoke.py` | `scripts/tools/circle_depth_viewer.py` | `from scripts.tools import circle_depth_viewer` |
| `tests/test_migrated_tools_smoke.py` | `scripts/tools/fov_lidar_viewer.py` | `from scripts.tools import fov_lidar_viewer` |
| `tests/test_migrated_tools_smoke.py` | `scripts/tools/lf_lidar_viewer.py` | `from scripts.tools import lf_lidar_viewer` |
| `tests/test_migrated_tools_smoke.py` | `scripts/tools/mars_white_timeseries_viewer.py` | `from scripts.tools import mars_white_timeseries_viewer` |
| `tests/test_online_interp_preprocess.py` | `scripts/tools/online_interp_preprocess.py` | `from scripts.tools.online_interp_preprocess import FieldOffsetState, OnlineInterpConfig, OnlineInterpPreprocessor` |

## 4. `12/01-02` Retained Scripts Status (`15 .py + 1 .html`)

| Script | Role | Key `lf_common` / `scripts/tools/` Dependencies |
|---|---|---|
| `scripts/tools/b1_9x9_core.py` | Shared core for MARS-6500 9x9 (SN: CFR24070002) Board 1 (680 mm circle) calibration & real | (standalone / HTML asset) |
| `scripts/tools/b1_9x9_ranging_viewer.py` | Minimalist Real-Time Ranging Viewer for MARS-6500 9x9 (SN: CFR24070002) + Titan M1-R LiDAR | `b1_9x9_core`, `lf_common.camera (level=0)`, `lf_common.io (level=0)`, `lf_common.viewer (level=0)`, `lf_lidar_viewer` |
| `scripts/tools/capture_dark_and_leak_check.py` | Formal dark-field sweep and optical light-leak diagnostic for Daheng MARS-6500 (9x9 or 13x | `lf_common.camera (level=0)`, `lf_common.io (level=0)`, `lf_common.rig (level=0)` |
| `scripts/tools/capture_pupil_cards.py` | Multi-card front pupil-mask white-field / target capture and instant micro-image QA tool.  | `lf_common.camera (level=0)`, `lf_common.io (level=0)`, `lf_common.rig (level=0)` |
| `scripts/tools/capture_pupil_edge_sweep.py` | Experiment B capture tool: Black front pupil cards (OPEN, M4_half_L, M5_half_R, M2_ap25mm) | `calibrate_rig_limits`, `lf_common.camera (level=0)`, `lf_common.io (level=0)`, `lf_common.rig (level=0)` |
| `scripts/tools/capture_rgb_pupil_white.py` | Experiment A capture tool: RGB (Blue/Green/Red) pure-color MacBook white-field with black  | `lf_common.camera (level=0)`, `lf_common.io (level=0)`, `lf_common.rig (level=0)` |
| `scripts/tools/extract_20261130_lossless_cache.py` | Lossless multi-session raw cache & full white-field atlas extractor for 2026-11-30/12-01 c | (standalone / HTML asset) |
| `scripts/tools/fit_b1_9x9_calib.py` | Fit & freeze 9x9 Board 1 depth calibration JSON from a captured Viewer session (with exact | `b1_9x9_core`, `lf_common.io (level=0)` |
| `scripts/tools/lf_4d_fast_diff_engine.py` | Differentiable Fast 4D Light-Field Optical Operator Engine (IEEE FP32, TF32 Disabled). / D | (standalone / HTML asset) |
| `scripts/tools/lf_fast_station_viewer.py` | Minimalist capture-only multi-station fast Viewer for MARS-6500 (9x9 / 13x13) + Titan M1-R | `lf_common.io (level=0)`, `lf_common.rig (level=0)`, `lf_common.viewer (level=0)`, `lf_lidar_viewer`, `lf_turbulence_core` |
| `scripts/tools/lf_turbulence_core.py` | Core computation, DIMM seeing metrics, vibration separation, and 6-panel reporting / for s | `lf_common.io (level=0)` |
| `scripts/tools/lf_turbulence_viewer.py` | Minimalist Standalone Light-Field Turbulence & Vibration Observer Web Viewer. / Designed s | `lf_common.camera (level=0)`, `lf_common.io (level=0)`, `lf_common.rig (level=0)`, `lf_common.viewer (level=0)`, `lf_turbulence_core` |
| `scripts/tools/pupil_cards_viewer.py` | Minimalist one-click Web Viewer for V2.3 front pupil-mask white-field capture (MARS-6500). | `lf_common.camera (level=0)`, `lf_common.io (level=0)`, `lf_common.rig (level=0)`, `lf_common.viewer (level=0)` |
| `scripts/tools/render_rig_layout.py` | Render the motorized light-field cart physical layout & airflow schematic / directly from  | (standalone / HTML asset) |
| `scripts/tools/rgb_pupil_viewer.py` | Synced one-click Web Viewer for Experiment A (MacBook pure Blue/Green/Red white-field + bl | `lf_common.camera (level=0)`, `lf_common.viewer (level=0)` |
| `scripts/tools/rgb_screen_calibrator.html` | HTML calibration / viewer UI asset | (standalone / HTML asset) |

## 5. `tests/` Dependency Coverage (`18` test files)

| Test File | Target Module | Import Detail |
|---|---|---|
| `tests/test_1201_1202_tools_smoke.py` | `lf_common/camera.py` | `from lf_common.camera import CameraStreamWorker, MockCameraBackend` |
| `tests/test_1201_1202_tools_smoke.py` | `scripts/tools/b1_9x9_ranging_viewer.py` | `from scripts.tools import b1_9x9_ranging_viewer` |
| `tests/test_1201_1202_tools_smoke.py` | `scripts/tools/capture_dark_and_leak_check.py` | `from scripts.tools import capture_dark_and_leak_check` |
| `tests/test_1201_1202_tools_smoke.py` | `scripts/tools/capture_pupil_cards.py` | `from scripts.tools import capture_pupil_cards` |
| `tests/test_1201_1202_tools_smoke.py` | `scripts/tools/capture_rgb_pupil_white.py` | `from scripts.tools import capture_rgb_pupil_white` |
| `tests/test_1201_1202_tools_smoke.py` | `scripts/tools/lf_fast_station_viewer.py` | `from scripts.tools import lf_fast_station_viewer` |
| `tests/test_1201_1202_tools_smoke.py` | `scripts/tools/lf_turbulence_core.py` | `from scripts.tools import lf_turbulence_core` |
| `tests/test_1201_1202_tools_smoke.py` | `scripts/tools/lf_turbulence_viewer.py` | `from scripts.tools import lf_turbulence_viewer` |
| `tests/test_1201_1202_tools_smoke.py` | `scripts/tools/lf_turbulence_viewer.py` | `from scripts.tools.lf_turbulence_viewer import TurbulenceSourceWorker` |
| `tests/test_1201_1202_tools_smoke.py` | `scripts/tools/pupil_cards_viewer.py` | `from scripts.tools import pupil_cards_viewer` |
| `tests/test_1201_1202_tools_smoke.py` | `scripts/tools/rgb_pupil_viewer.py` | `from scripts.tools import rgb_pupil_viewer` |
| `tests/test_branch_validation_tools.py` | `scripts/calibration_validation/doc_state_check.py` | `from scripts.calibration_validation import doc_state_check` |
| `tests/test_branch_validation_tools.py` | `scripts/calibration_validation/errata_check.py` | `from scripts.calibration_validation import errata_check` |
| `tests/test_lf_common_camera.py` | `lf_common/camera.py` | `from lf_common.camera import CameraStreamWorker, GX_PIXEL_FORMAT_MONO12, MockCameraBackend, _select_device_from_list` |
| `tests/test_lf_common_io.py` | `lf_common/io.py` | `from lf_common.io import compute_exact_u16_stats, compute_u8_raw_stats, compute_u16_histogram_stats, macro_upright` |
| `tests/test_lf_common_rig.py` | `lf_common/rig.py` | `from lf_common.rig import DualRigController, MockEafBackend, RealRigHardware, ZwoEafDllBackend` |
| `tests/test_lf_common_viewer.py` | `lf_common/viewer.py` | `from lf_common.viewer import create_viewer_server, encode_jpg, make_placeholder_jpg, send_html` |
| `tests/test_maintenance_reorganize_local_data.py` | `scripts/maintenance/reorganize_local_data.py` | `from scripts.maintenance import reorganize_local_data` |
| `tests/test_mer3_remap_adapter.py` | `scripts/tools/decode_mer3_subaperture.py` | `from scripts.tools.decode_mer3_subaperture import extract_gray_views` |
| `tests/test_mer3_white_timeseries_capture.py` | `scripts/tools/capture_mer3_white_timeseries.py` | `from scripts.tools import capture_mer3_white_timeseries` |
| `tests/test_migrated_tools_smoke.py` | `lf_common/camera.py` | `from lf_common.camera import CameraStreamWorker, DahengCameraBackend, MockCameraBackend, _read_gxipy_temps` |
| `tests/test_migrated_tools_smoke.py` | `lf_common/io.py` | `from lf_common.io import compute_u16_histogram_stats` |
| `tests/test_migrated_tools_smoke.py` | `lf_common/rig.py` | `from lf_common.rig import DualRigController, MockEafBackend` |
| `tests/test_migrated_tools_smoke.py` | `lf_common/viewer.py` | `from lf_common.viewer import parse_query_params` |
| `tests/test_migrated_tools_smoke.py` | `scripts/tools/calibrate_rig_limits.py` | `from scripts.tools import calibrate_rig_limits` |
| `tests/test_migrated_tools_smoke.py` | `scripts/tools/capture_white_matrix.py` | `from scripts.tools import capture_white_matrix` |
| `tests/test_migrated_tools_smoke.py` | `scripts/tools/circle_depth_viewer.py` | `from scripts.tools import circle_depth_viewer` |
| `tests/test_migrated_tools_smoke.py` | `scripts/tools/fov_lidar_viewer.py` | `from scripts.tools import fov_lidar_viewer` |
| `tests/test_migrated_tools_smoke.py` | `scripts/tools/lf_lidar_viewer.py` | `from scripts.tools import lf_lidar_viewer` |
| `tests/test_migrated_tools_smoke.py` | `scripts/tools/mars_white_timeseries_viewer.py` | `from scripts.tools import mars_white_timeseries_viewer` |
| `tests/test_online_interp_preprocess.py` | `scripts/tools/online_interp_preprocess.py` | `from scripts.tools.online_interp_preprocess import FieldOffsetState, OnlineInterpConfig, OnlineInterpPreprocessor` |

## 6. Cross-Boundary References into `archive/`

| Caller | `archive/` Target | Kind |
|---|---|---|
| `scripts/calibration_validation/e21_frontend_line/frontend_line_0524_0526_2.py` | `archive/field_disparity_analysis/epi_slope_vs_perview.py` | `ast_import (from archive.field_disparity_analysis import epi_slope_vs_perview)` |
| `.gitignore` | `archive/debug_probes_202605/block_granularity_probe/summary.json` | `rel_path` |
| `docs/calibration/audits/20260925/README.md` | `archive/scripts_202610_audits/audit_calibration_inventory.py` | `rel_path` |
| `docs/calibration/audits/20260925/README.md` | `archive/scripts_202610_audits/build_calibration_audit_report.py` | `rel_path` |
| `docs/calibration/audits/20260925/README.md` | `archive/scripts_202610_audits/check_calibration_inventory.py` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.json` | `archive/README.md` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.json` | `archive/bad_pixel_and_defect_review/bad_pixel_roi_review__20251222__review_index.md` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.json` | `archive/bad_pixel_and_defect_review/badpixel_precision_sweep.py` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.json` | `archive/bad_pixel_and_defect_review/verify_production_bad_pixels.py` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.json` | `archive/center_lattice_raw_calib/center_ideal_model_compare.py` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.json` | `archive/center_lattice_raw_calib/center_refit_after_mask_20251222__center_refit_summary.txt` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.json` | `archive/center_lattice_raw_calib/compare_circle11_paraboloid7_refine.py` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.json` | `archive/center_lattice_raw_calib/mla_centers_20251222__mla_centers_local_ideal_crops_summary.txt` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.json` | `archive/center_lattice_raw_calib/slope_centers_1203_1222_cross_remap__stripe_diagnostics__stripe_findings.md` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.json` | `archive/center_lattice_raw_calib/slope_centers_1203_1222_cross_remap__summary.md` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.json` | `archive/center_lattice_raw_calib/test_circle_vs_paraboloid.py` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.json` | `archive/center_lattice_raw_calib/test_robust_lattice.py` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.json` | `archive/cra_simulation/pupil_cra_sim_raw__simulate_cra_raw_mosaic.py` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.json` | `archive/cra_simulation/pupil_cra_sim_raw__summary.md` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.json` | `archive/optical_checkerboard_simulation/matlab_checkerboard_blur_robustness__matlab_checkerboard_blur_summary.csv` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.json` | `archive/optical_checkerboard_simulation/test_matlab_checkerboard_blur_robustness.m` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.json` | `archive/optical_checkerboard_simulation/test_scheme2_line_intersection.py` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.json` | `archive/white_balance/white_scale_basis_20251031__white_scale_diagnostics.txt` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.json` | `archive/white_balance/white_scale_basis_20251222__white_scale_diagnostics.txt` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.md` | `archive/README.md` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.md` | `archive/bad_pixel_and_defect_review/bad_pixel_roi_review__20251222__review_index.md` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.md` | `archive/bad_pixel_and_defect_review/badpixel_precision_sweep.py` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.md` | `archive/bad_pixel_and_defect_review/verify_production_bad_pixels.py` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.md` | `archive/center_lattice_raw_calib/center_ideal_model_compare.py` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.md` | `archive/center_lattice_raw_calib/center_refit_after_mask_20251222__center_refit_summary.txt` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.md` | `archive/center_lattice_raw_calib/compare_circle11_paraboloid7_refine.py` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.md` | `archive/center_lattice_raw_calib/mla_centers_20251222__mla_centers_local_ideal_crops_summary.txt` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.md` | `archive/center_lattice_raw_calib/slope_centers_1203_1222_cross_remap__stripe_diagnostics__stripe_findings.md` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.md` | `archive/center_lattice_raw_calib/slope_centers_1203_1222_cross_remap__summary.md` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.md` | `archive/center_lattice_raw_calib/test_circle_vs_paraboloid.py` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.md` | `archive/center_lattice_raw_calib/test_robust_lattice.py` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.md` | `archive/cra_simulation/pupil_cra_sim_raw__simulate_cra_raw_mosaic.py` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.md` | `archive/cra_simulation/pupil_cra_sim_raw__summary.md` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.md` | `archive/optical_checkerboard_simulation/matlab_checkerboard_blur_robustness__matlab_checkerboard_blur_summary.csv` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.md` | `archive/optical_checkerboard_simulation/test_matlab_checkerboard_blur_robustness.m` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.md` | `archive/optical_checkerboard_simulation/test_scheme2_line_intersection.py` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.md` | `archive/white_balance/white_scale_basis_20251031__white_scale_diagnostics.txt` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/frontend_evidence.md` | `archive/white_balance/white_scale_basis_20251222__white_scale_diagnostics.txt` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/geometry_photo_evidence.json` | `archive/field_disparity_analysis/disparity_depth_sampling_comparison.py` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/geometry_photo_evidence.json` | `archive/field_disparity_analysis/epi_slope_vs_perview.py` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/geometry_photo_evidence.json` | `archive/pointboard_probe/pointboard_probe__pointboard_corr_shift_validation.py` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/geometry_photo_evidence.md` | `archive/field_disparity_analysis/disparity_depth_sampling_comparison.py` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/geometry_photo_evidence.md` | `archive/field_disparity_analysis/epi_slope_vs_perview.py` | `rel_path` |
| `docs/calibration/audits/20260925/evidence/geometry_photo_evidence.md` | `archive/pointboard_probe/pointboard_probe__pointboard_corr_shift_validation.py` | `rel_path` |
| `docs/calibration/audits/20260925/family_evidence/local_optical_continuity.json` | `archive/field_disparity_analysis/disparity_depth_sampling_comparison.py` | `rel_path` |
| `docs/calibration/audits/20260925/family_evidence/local_optical_continuity.md` | `archive/field_disparity_analysis/disparity_depth_sampling_comparison.py` | `rel_path` |
| `docs/calibration/audits/20260925/hdrive_supplement_20260930.md` | `archive/scripts_202610_audits/audit_hdrive_calibration.py` | `rel_path` |
| `docs/calibration/audits/20260925/hdrive_supplement_20260930.md` | `archive/scripts_202610_audits/check_hdrive_source_identity.py` | `rel_path` |
| `docs/calibration/coverage_matrix.json` | `archive/README.md` | `rel_path` |
| `docs/calibration/coverage_matrix.json` | `archive/bad_pixel_and_defect_review/bad_pixel_roi_review__20251222__review_index.md` | `rel_path` |
| `docs/calibration/coverage_matrix.json` | `archive/bad_pixel_and_defect_review/badpixel_precision_sweep.py` | `rel_path` |
| `docs/calibration/coverage_matrix.json` | `archive/bad_pixel_and_defect_review/verify_production_bad_pixels.py` | `rel_path` |
| `docs/calibration/coverage_matrix.json` | `archive/center_lattice_raw_calib/center_ideal_model_compare.py` | `rel_path` |
| `docs/calibration/coverage_matrix.json` | `archive/center_lattice_raw_calib/center_refit_after_mask_20251222__center_refit_summary.txt` | `rel_path` |
| `docs/calibration/coverage_matrix.json` | `archive/center_lattice_raw_calib/compare_circle11_paraboloid7_refine.py` | `rel_path` |
| `docs/calibration/coverage_matrix.json` | `archive/center_lattice_raw_calib/mla_centers_20251222__mla_centers_local_ideal_crops_summary.txt` | `rel_path` |
| `docs/calibration/coverage_matrix.json` | `archive/center_lattice_raw_calib/slope_centers_1203_1222_cross_remap__stripe_diagnostics__stripe_findings.md` | `rel_path` |
| `docs/calibration/coverage_matrix.json` | `archive/center_lattice_raw_calib/slope_centers_1203_1222_cross_remap__summary.md` | `rel_path` |
| `docs/calibration/coverage_matrix.json` | `archive/center_lattice_raw_calib/test_circle_vs_paraboloid.py` | `rel_path` |
| `docs/calibration/coverage_matrix.json` | `archive/center_lattice_raw_calib/test_robust_lattice.py` | `rel_path` |
| `docs/calibration/coverage_matrix.json` | `archive/cra_simulation/pupil_cra_sim_raw__simulate_cra_raw_mosaic.py` | `rel_path` |
| `docs/calibration/coverage_matrix.json` | `archive/cra_simulation/pupil_cra_sim_raw__summary.md` | `rel_path` |
| `docs/calibration/coverage_matrix.json` | `archive/field_disparity_analysis/disparity_depth_sampling_comparison.py` | `rel_path` |
| `docs/calibration/coverage_matrix.json` | `archive/field_disparity_analysis/epi_slope_vs_perview.py` | `rel_path` |
| `docs/calibration/coverage_matrix.json` | `archive/optical_checkerboard_simulation/matlab_checkerboard_blur_robustness__matlab_checkerboard_blur_summary.csv` | `rel_path` |
| `docs/calibration/coverage_matrix.json` | `archive/optical_checkerboard_simulation/test_matlab_checkerboard_blur_robustness.m` | `rel_path` |
| `docs/calibration/coverage_matrix.json` | `archive/optical_checkerboard_simulation/test_scheme2_line_intersection.py` | `rel_path` |
| `docs/calibration/coverage_matrix.json` | `archive/pointboard_probe/pointboard_probe__pointboard_corr_shift_validation.py` | `rel_path` |
| `docs/calibration/coverage_matrix.json` | `archive/white_balance/white_scale_basis_20251031__white_scale_diagnostics.txt` | `rel_path` |
| `docs/calibration/coverage_matrix.json` | `archive/white_balance/white_scale_basis_20251222__white_scale_diagnostics.txt` | `rel_path` |
| `docs/calibration/errata.md` | `archive/scripts_202610_circle_v5/analyze_13x13_white_mixing.py` | `rel_path` |
| `docs/calibration/errata.md` | `archive/scripts_202610_mer3_7x7/analyze_mer3_disparity_geometry.py` | `rel_path` |
| `docs/calibration/errata.md` | `archive/scripts_202610_mer3_7x7/measure_mer3_fnumber_blur_growth.py` | `rel_path` |
| `docs/calibration/experiments/20261010_mer3_7x7_foam_exposure_dark.md` | `archive/scripts_202610_mer3_7x7/analyze_galaxy_exposure_stack.py` | `rel_path` |
| `docs/calibration/experiments/20261012_mer3_7x7_checkerboard_batch.md` | `archive/scripts_202610_mer3_7x7/analyze_mer3_disparity_geometry.py` | `rel_path` |
| `docs/calibration/experiments/20261012_mer3_aperture_sweep.md` | `archive/scripts_202610_mer3_7x7/inspect_mer3_aperture_sweep.py` | `rel_path` |
| `docs/calibration/experiments/20261012_mer3_disparity_theory_comparison.md` | `archive/scripts_202610_mer3_7x7/plot_mer3_disparity_theory.py` | `rel_path` |
| `docs/calibration/experiments/20261012_mer3_pupil_mask_sweep.md` | `archive/scripts_202610_mer3_7x7/inspect_mer3_mask_sweep.py` | `rel_path` |
| `docs/calibration/experiments/20261015_mars65_aperture_white.md` | `archive/scripts_202610_mars65_w01/analyze_mars65_aperture_white.py` | `rel_path` |
| `docs/calibration/experiments/20261015_mer3_angular_mixing.md` | `archive/scripts_202610_mer3_7x7/analyze_mer3_angular_mixing.py` | `rel_path` |
| `docs/calibration/experiments/20261015_mer3_angular_mixing.md` | `archive/scripts_202610_mer3_7x7/mer3_mixing_model.py` | `rel_path` |
| `docs/calibration/experiments/20261015_mer3_foam_and_batch2.md` | `archive/scripts_202610_mer3_7x7/analyze_mer3_stopped_batch.py` | `rel_path` |
| `docs/calibration/experiments/20261015_mer3_foam_and_batch2.md` | `archive/scripts_202610_mer3_7x7/inspect_mer3_foam_groups.py` | `rel_path` |
| `docs/calibration/experiments/20261015_mer3_mla_surface.md` | `archive/scripts_202610_mer3_7x7/analyze_mer3_mla_surface.py` | `rel_path` |
| `docs/calibration/experiments/20261015_mer3_stopped_checkerboards.md` | `archive/scripts_202610_mer3_7x7/analyze_mer3_stopped_batch.py` | `rel_path` |
| `docs/calibration/experiments/20261110_mer3_checkerboard_disparity.md` | `archive/scripts_202610_mer3_7x7/analyze_mer3_current_checkerboards.py` | `rel_path` |
| `docs/calibration/experiments/20261110_mer3_fnumber_and_gap.md` | `archive/scripts_202610_mer3_7x7/measure_mer3_fnumber_blur_growth.py` | `rel_path` |
| `docs/calibration/experiments/20261110_mer3_fnumber_and_gap.md` | `archive/scripts_202610_mer3_7x7/measure_mer3_fnumber_percell.py` | `rel_path` |
| `docs/calibration/experiments/20261113_20250802_capture_mapping.md` | `archive/scripts_202611_20250802/check_20250802_scene_transfer.py` | `rel_path` |
| `docs/calibration/experiments/20261113_20250802_capture_mapping.md` | `archive/scripts_202611_20250802/map_20250802_capture_segments.py` | `rel_path` |
| `docs/calibration/experiments/20261113_20250802_checkerboard_audit.md` | `archive/scripts_202611_20250802/audit_20250802_checkerboards.py` | `rel_path` |
| `docs/calibration/experiments/20261113_20250802_checkerboard_audit.md` | `archive/scripts_202611_20250802/inspect_20250802_checkerboards_matlab.m` | `rel_path` |
| `docs/calibration/experiments/20261113_20250802_coarse_field.md` | `archive/scripts_202611_20250802/fit_20250802_coarse_field.py` | `rel_path` |
| `docs/calibration/experiments/20261113_20250802_disp2depth.md` | `archive/scripts_202611_20250802/calibrate_20250802_disp2depth.py` | `rel_path` |
| `docs/calibration/experiments/20261113_20250802_disp2depth.md` | `archive/scripts_202611_20250802/detect_20250802_multiview_checkerboards.m` | `rel_path` |
| `docs/calibration/experiments/20261113_20250802_field_coverage.md` | `archive/scripts_202611_20250802/audit_20250802_field_coverage.py` | `rel_path` |
| `docs/calibration/experiments/20261113_20250802_group_calibration.md` | `archive/scripts_202611_20250802/calibrate_20250802_groups.py` | `rel_path` |
| `docs/calibration/experiments/20261113_20250802_joint_field.md` | `archive/scripts_202611_20250802/fit_20250802_coarse_field.py` | `rel_path` |
| `docs/calibration/experiments/20261113_20250802_joint_field.md` | `archive/scripts_202611_20250802/fit_20250802_joint_field.py` | `rel_path` |
| `docs/calibration/experiments/20261116_mer3_aperture_series.md` | `archive/scripts_202610_mer3_7x7/analyze_mer3_angular_mixing.py` | `rel_path` |
| `docs/calibration/experiments/20261116_mer3_aperture_series.md` | `archive/scripts_202610_mer3_7x7/analyze_mer3_aperture_series.py` | `rel_path` |
| `docs/calibration/experiments/20261116_mer3_aperture_series.md` | `archive/scripts_202610_mer3_7x7/analyze_mer3_current_checkerboards.py` | `rel_path` |
| `docs/calibration/experiments/20261116_mer3_aperture_series.md` | `archive/scripts_202610_mer3_7x7/measure_mer3_fnumber_blur_growth.py` | `rel_path` |
| `docs/calibration/experiments/20261116_mer3_aperture_series.md` | `archive/scripts_202610_mer3_7x7/measure_mer3_fnumber_percell.py` | `rel_path` |
| `docs/calibration/imaging_framework.md` | `archive/scripts_202610_circle_v5/analyze_13x13_white_mixing.py` | `rel_path` |
| `docs/calibration/imaging_framework.md` | `archive/scripts_202610_circle_v5/probe_centroid_field_loao.py` | `rel_path` |
| `docs/calibration/imaging_framework.md` | `archive/scripts_202610_circle_v5/probe_circle_centroid_longrange.py` | `rel_path` |
| `docs/calibration/imaging_framework.md` | `archive/scripts_202610_circle_v5/probe_circle_centroid_p1.py` | `rel_path` |
| `docs/pipeline/dataset_processing_flows.md` | `archive/white_balance/white_1222_vs_1203_quick.py` | `rel_path` |
| `scripts/tools/calibrate_13x13_degradation_operator.py` | `archive/scripts_202611_13x13_mle_precursors/eval_100m_forward_mle.py` | `rel_path` |
| `scripts/tools/raw_domain_mle_core.py` | `archive/scripts_202611_13x13_mle_precursors/calibrate_13x13_forward_model.py` | `rel_path` |
| `tests/test_maintenance_reorganize_local_data.py` | `archive/debug_probes_202605/compare_robust.py` | `rel_path` |

## 7. Archived, Deleted & Relocated Legacy Artifacts (Commits `87838a3` & `95e657f`)

- **Archived into `archive/` (`135` files moved in `87838a3`)**:
  - `archive/calibration_validation_misc/` (`16` files from `scripts/calibration_validation/misc/`)
  - `archive/mla13_reanalysis_20261022/` (`25` files from `scripts/tools/mla13_reanalysis/`)
  - `archive/scripts_202610_audits/` (`10` files)
  - `archive/scripts_202610_circle_v5/` (`42` files, incl. `Start_Circle_Depth_Viewer.cmd`, `Circle_Depth_Viewer_README.md`, `start_circle_depth_viewer.ps1`; `TargetMeter` extracted into `lf_common/circle_target.py` in `3320170`)
  - `archive/scripts_202610_legacy_launchers/` (`2` files from `scripts/launchers/`)
  - `archive/scripts_202610_mars65_w01/` (`1` file)
  - `archive/scripts_202610_mer3_7x7/` (`22` files)
  - `archive/scripts_202611_13x13_mle_precursors/` (`7` files)
  - `archive/scripts_202611_20250802/` (`10` files)
- **Deleted redundant scripts (`8` tracked files removed in `87838a3`)**:
  - `scripts/launchers/preprocess_checkforcalib_1222.py`
  - `scripts/tools/apply_circle_model_20m.py`
  - `scripts/tools/extract_circle_roi_statistics.py`
  - `scripts/tools/prepare_circle_single_frame.py`
  - `scripts/tools/prepare_v5_historical_circles.py`
  - `scripts/tools/verify_circle_v5_candidate.py`
  - `scripts/tools/repair_agy_real_visual_qa.ps1`
  - `scripts/tools/run_agy_real_visual_qa.ps1`
- **Relocated calibration board deliverable (`87838a3`)**:
  - `output/pdf/checkerboard_1000x700mm_9x6_grid100mm.pdf` moved to `outputs/calibration-boards/checkerboard_1000x700mm_9x6_grid100mm.pdf` (SHA-256 `eeaf083eeb73b08cf1beb870c3c20957930f98c5348305ac360d24cc584d60cb` preserved); `/output/` added to `.gitignore`.
- **Migrated legacy `experiments/<subdir>/` -> `evidence/<subdir>/` (`11` directories in `95e657f`)**: `20260930_all_sl_datasets`, `20260930_corner_2x2_half_table`, `20260930_extrinsic_objectives`, `20260930_kd_stability`, `20260930_qualification_inventory`, `20260930_reference_checks`, `20260930_sl_sampling_residuals`, `20261002_model_2x2_column`, `20261002_model_dspace_correction`, `20261004_image_domain_field`, `20261012_mask_vignetting_e47`.
