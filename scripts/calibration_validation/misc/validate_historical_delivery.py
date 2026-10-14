"""Cross-check the final historical coverage, joined table and local report links.

This validates delivery consistency, not scientific accuracy or physical identity.
It reads existing evidence and writes only a derived validation summary.
"""

from __future__ import annotations

from configs.contracts import RUNS_ROOT, resolve_runtime_path

import csv
import json
import re
from pathlib import Path
from urllib.parse import unquote

from scripts.calibration_validation.common.historical_synthesis import model_summary_paths


REPO = Path(__file__).resolve().parents[3]
DOC = REPO / "docs/calibration"
OUT = RUNS_ROOT / 'calibration/20261009_historical_synthesis'


def read_json(path):
    # Recorded artifact paths may predate the tmp/ -> runs/ split; map them at read time.
    return json.loads(resolve_runtime_path(path).read_text(encoding="utf-8"))


def main():
    coverage = read_json(DOC / "coverage_matrix.json")
    failures = []
    checks = {}

    def check(name, condition, detail=None):
        checks[name] = {"passed": bool(condition), "detail": detail}
        if not condition:
            failures.append(name)

    families = coverage["families"]
    roots = coverage["root_reconciliation"]
    experiments = coverage["current_experiment_evidence"]
    by_id = {entry["id"]: entry for entry in experiments}
    # Counts that grow with new work are read from the matrix itself (KI-05); the
    # 2026-10-09 root snapshot sizes below are fixed historical facts.
    check("unique_workgroups_match_inventory_scope", len({x["id"] for x in families}) == len(families)
          == coverage["inventory_scope"]["workgroup_rows"], {"workgroups": len(families)})
    check("204_unique_old_roots", len({x["root"] for x in roots}) == len(roots) == 204)
    check("46_separate_new_top_entries", len(coverage["new_top_level_entries_20261009"]) == 46)
    last = max(int(e["id"][1:]) for e in experiments)
    check("contiguous_E_registry", set(by_id) == {f"E{i:02d}" for i in range(1, last + 1)}
          and len(experiments) == last, {"last": f"E{last:02d}"})
    check("E17_not_executed", by_id["E17"]["status"] == "future_optional_not_executed")
    definitions = set(coverage["check_definitions"])
    check("11_checks_per_workgroup", len(definitions) == 11
          and all(set(f["checks"]) == definitions for f in families))
    check("known_statuses", all(c["status"] in coverage["statuses"]
          for f in families for c in f["checks"].values()))
    check("96_previous_unknowns_refreshed", sum(
        bool(r.get("bounded_refresh_20261009", {}).get("was_unclassified")) for r in roots) == 96)

    reports = []
    for number in range(24, last + 1):
        entry = by_id[f"E{number}"]
        reports.append(Path(entry["report"]))
    check("reports_from_E24_exist", len(reports) == last - 23 and all(p.is_file() for p in reports),
          {"reports": len(reports)})
    current = [DOC / name for name in ["README.md", "historical_synthesis.md", "spatial_calibration_routes.md", "families.md",
               "coverage_matrix.md", "conclusions.md", "next_experiments.md",
               "offline_cross_family_handoff.md"]]
    links = []
    missing = []
    for path in current + reports:
        content = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
        for match in re.finditer(r"!?\[[^\]\n]*\]\((<[^>\n]+>|[^)\n]+)\)", content):
            target = match.group(1).strip().strip("<>")
            if re.match(r"^(https?|thread|codex|app|mailto)://", target) or target.startswith("#"):
                continue
            target = unquote(target.split("#", 1)[0])
            # Named Linux-host paths are provenance links, not local deliverables.
            if target.startswith(("/home/", "/tmp/")):
                continue
            file_target = re.sub(r":\d+(?::\d+)?$", "", target)
            resolved = Path(file_target) if Path(file_target).is_absolute() else path.parent / file_target
            record = {"source": str(path.relative_to(REPO)), "target": target}
            links.append(record)
            if not resolved.exists():
                missing.append(record)
    check("local_markdown_links_exist", not missing,
          {"links_checked": len(links), "missing": missing})

    with (OUT / "historical_measurement_table.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = {row["dataset"]: row for row in csv.DictReader(handle)}
    check("28_joined_reference_entries", len(rows) == 28)
    model_differences = {}
    for policy, path in model_summary_paths():
        model = read_json(path)
        values = [r for r in model["results"] if r["train_ref"] == r["eval_ref"] == "pnp"]
        errors = []
        for result in values:
            row = rows.get(result["dataset"], {})
            for field, source in [("frames", "n"), ("raw_mae_mm", "raw_mae"),
                                  ("dspace_mae_mm", "dspace_mae"),
                                  ("field_minus_raw_p", "wilcoxon")]:
                key = f"V6_{policy}_{field}"
                if not row.get(key):
                    errors.append(float("inf"))
                else:
                    errors.append(abs(float(row[key]) - float(result[source])))
        maximum = max(errors, default=float("inf"))
        model_differences[policy] = {"batches": len(values), "maximum_abs_difference": maximum}
    check("all_four_model_table_branches_match_sources",
          all(v["maximum_abs_difference"] == 0.0 for v in model_differences.values()), model_differences)

    model = read_json(RUNS_ROOT / 'calibration/20261009_history_model_batch/summary_complete.json')
    counts = model["counts"]
    check("655_readable_model_outputs", counts["primary"]["outputs_readable"] == 434
          and counts["p999"]["outputs_readable"] == 221)
    check("distance_holdout_missing_frames_accounted", counts["depth3"]["frames_evaluated_any_fold"] == 427
          and counts["depth3"]["frames_unscored_due_to_fold_requirements"] == 7
          and counts["depth3_p999"]["frames_evaluated_any_fold"] == 214
          and counts["depth3_p999"]["frames_unscored_due_to_fold_requirements"] == 7)
    check("V6_full_map_anchor_zero", model["anchors"]["codec_anchor_verification"]["full_map_vs_E10_max_abs_diff"] == 0.0)
    check("lossless_transfer", counts["lossless_transfer"]["all_byte_exact"])
    texture_root = RUNS_ROOT / 'calibration/20261009_texture_sl_e37'
    texture = read_json(texture_root / "summary.json")
    inputs = read_json(texture_root / "inputs/input_checks.json")
    anchor = read_json(texture_root / "texture_optimizer_anchor.json")
    check("E37_44_texture_57_checker_source_frames",
          texture["texture_frames"] == inputs["texture_frames"] == 44
          and texture["checker_frames"] == inputs["corner_frames"] == 57
          and inputs["corner_points"] == 14481)
    check("E37_known_2D_displacement_recovered", anchor["max_component_error_px"] < .001)
    check("E37_all_native_SL_projection_contracts_recovered", all(
        d["raw_SL_swap_projection_support_min"] > .996
        and d["raw_SL_swap_projection_z_median_error_min_max_mm"][1] < .0001 for d in inputs["datasets"]))
    raw_rows = [r for r in texture["results"] if r["method"] == "raw"]
    check("E37_common_coverage_and_positive_inverse", len(raw_rows) == 3
          and sum(r["tracker_shared_points"] for r in raw_rows) == 78829
          and all(r["checker_shared_points"] == r["checker_requested_points"]
                  == r["checker_state_valid_inverse"] for r in texture["results"])
          and all(r["tracker_shared_points"] == r["tracker_state_valid_inverse"]
                  and r["photo_min_query_coverage"] == 1.0 for r in texture["results"]))
    check("E37_corner_field_transfers_44_of_44_texture_images", sum(
        r["wins_a"] for r in texture["paired_comparisons"]
        if r["domain"] == "tracker" and r["a"] == "corner_vector" and r["b"] == "raw") == 44)

    ordinary_root = RUNS_ROOT / 'calibration/20261009_natural_texture_e38'
    ordinary_inputs = read_json(ordinary_root / "inputs/input_checks.json")
    ordinary = read_json(ordinary_root / "interleaved5/summary.json")
    tracks = read_json(ordinary_root / "tracker/interleaved5_summary.json")
    audit = read_json(ordinary_root / "tracker/independent_validation.json")
    joint = read_json(ordinary_root / "solver/synthetic_checks.json")
    transfer = read_json(ordinary_root / "transfer/results.json")
    check("E38_247_real_221_photo_142_bound_checker_inputs",
          ordinary_inputs["natural_published_frames"] == 247
          and ordinary_inputs["checker_published_frames"] == 221
          and ordinary_inputs["bound_corner_frames"] == 142
          and ordinary_inputs["total_corner_points"] == 12496)
    check("E38_all_selected_depths_fresh_and_source_anchors_zero", all(
        d["selected_depth_freshness_defects"] == 0
        and d["bound_primary_center_max_error_px"] == 0
        and d["P_equals_KT_max_abs"] == 0 for d in ordinary_inputs["datasets"])
        and ordinary_inputs["boundaries"]["stale_repaired_staging_projection_count"] == 123)
    main_infos = list((ordinary_root / "interleaved5").glob("*/fold*/fit_info.json"))
    splits = [read_json(p) for p in main_infos]
    leakage = [dict(dataset=s["dataset"], fold=s["fold"]) for s in splits
               if (set(s["train_natural_photo_keys"]) | set(s["train_checker_photo_keys"])
                   | set(s["train_corner_keys"])) & set(s["test_image_keys"])
               or set(s["train_corner_keys"]) & set(s["test_corner_keys"])
               or set(s["train_checker_photo_keys"]) != set(s["train_corner_keys"])]
    test_ids = [(s["dataset"], k) for s in splits for k in s["test_image_keys"]]
    check("E38_25_fold_rosters_no_new_fit_leakage_and_unique389_test_images",
          len(splits) == 25 and not leakage and len(test_ids) == len(set(test_ids)) == 389,
          {"leakage": leakage, "test_images": len(test_ids)})
    with (ordinary_root / "interleaved5/photo_per_frame.csv").open(encoding="utf-8-sig", newline="") as handle:
        photo_count = sum(1 for _ in csv.DictReader(handle))
    with (ordinary_root / "interleaved5/corner_per_frame.csv").open(encoding="utf-8-sig", newline="") as handle:
        corner_count = sum(1 for _ in csv.DictReader(handle))
    check("E38_3890_photo_1420_corner_rows_all247_scene_frames_evaluated",
          photo_count == 3890 and corner_count == 1420
          and tracks["evaluated_frame_count"] == tracks["manifest_natural_frame_count"] == 247
          and not tracks["not_evaluated_natural_frames"])
    checker_raw = [r for r in ordinary["results"] if r["group"] == "checkerboard" and r["method"] == "raw"]
    track_raw = [r for r in tracks["results"] if r["group"] == "all" and r["method"] == "raw"]
    check("E38_12472_checker_and148389_scene_common_centers_inverse_failures_zero",
          sum(r["checker_requested_points"] for r in checker_raw) == 12496
          and sum(r["checker_common_points"] for r in checker_raw) == 12472
          and sum(r["common_points"] for r in track_raw) == 148389
          and sum(r["detected_points"] for r in track_raw) == 162686
          and all(r["checker_invalid_inverse"] == 0 for r in ordinary["results"])
          and all(r["per_method_invalid_inverse"] == 0 for r in tracks["results"]))
    check("E38_joint_solver_identifiability_and_test_mutation_anchors",
          joint["status"] == "passed" and joint["test_mutation_parameter_max_difference"] == 0
          and joint["gauge_prediction_max_difference_px"] == 0
          and joint["fixed_curve_A_C_unchanged"]
          and joint["single_plane_conditioning"]["unnormalized_AC_design_rank"] == 1
          and joint["joint_all_frame_max_forward_error_px"] < .003)
    check("E38_independent_recalculation_and_transfer_curve_anchors",
          audit["status"] == "passed"
          and audit["main_prediction_recalculation"]["file_method_rows"] == 2470
          and audit["main_prediction_recalculation"]["max_CSV_MAE_difference_mm"] == 0
          and audit["main_prediction_recalculation"]["fit_info_vs_archive_AC_max_abs"] == 0
          and audit["coordinate_reflection"]["actual_transfer_fields_vs_independent_manual_reflection_max_abs_px"] == 0
          and audit["target_curve_refit"]["natural_target_images_used_in_refit"] == 0
          and audit["target_curve_refit"]["maximum_training_D_prediction_difference_px"] < 3e-9
          and audit["source_field_provenance"]["not_the_all_checker_attachment_field"]
          and audit["empty_result_guard"]["observed_command_exit_code"] == 1)
    attach_infos = [read_json(p) for p in (ordinary_root / "all_checker/full_checker").glob("*/fold0/fit_info.json")]
    check("E38_all221_checker_photo_attachment_has_no_real_fit",
          len(attach_infos) == 5 and sum(len(s["train_checker_photo_keys"]) for s in attach_infos) == 221
          and sum(len(s["train_corner_keys"]) for s in attach_infos) == 142
          and all(not s["train_natural_photo_keys"] for s in attach_infos))
    scene_specs = [("full_checker", "", "real", 66), ("real1_to_real2", "real1/", "real2/", 34),
                   ("real2_to_real1", "real2/", "real1/", 32)]
    scene_valid = True
    for scheme, source, target, n in scene_specs:
        s = read_json(ordinary_root / scheme / "20251031/fold0/fit_info.json")
        scene_valid &= len(s["test_image_keys"]) == n
        scene_valid &= all(k.startswith(target) for k in s["test_image_keys"])
        scene_valid &= not (set(s["train_natural_photo_keys"]) & set(s["test_image_keys"]))
        scene_valid &= (all(k.startswith(source) for k in s["train_natural_photo_keys"])
                        if source else not s["train_natural_photo_keys"])
    check("E38_1031_whole_scene_rosters_and_four_transfer_directions", scene_valid
          and len(transfer["protocol"]) == 4 and len(transfer["results"]) == 15)
    frontend_root=RUNS_ROOT / 'calibration/20261010_flatfield_lattice_e39'
    frontend=read_json(frontend_root/"synthesis/validation.json")
    check("E39_389_main_214_annex_physical_identity_and_RAW_replay",
          frontend["passed"] and frontend["main_frames"]==389 and frontend["annex_frames"]==214
          and frontend["production_replay_max_dn"]==0 and not frontend["physical_point_identity_failures"]
          and all(r["main_variant_order_verified"] for r in frontend["packet_checks"].values()))
    source=read_json(frontend_root/"sources/source_summary.json")
    check("E39_468_RAW_sources_120_exact1031_centers",source["source_headers_all_complete"]
          and source["source_files_resolved"]==468 and source["source1031_identity"]["pixel_exact_frames"]==120)
    white=read_json(frontend_root/"white/summary.json")
    folds=[f for r in white["results"] for f in r["folds"]]
    check("E39_five_White_sources_143_exposures_train_test_disjoint",
          len(white["results"])==5 and frontend["white_valid_exposures"]==143
          and not white["temporal_noise_measured"] and bool(folds)
          and all(not(set(f["train_exposures"])&set(f["test_exposures"])) for f in folds))
    lattice=read_json(frontend_root/"lattice/validation.json")
    replay=read_json(frontend_root/"angular_common/audit/decoder_replay.json")
    solver=read_json(frontend_root/"synthesis/solver_all_families_anchor.json")
    check("E39_lattice_masks_repeat_candidates_and_five_solver_regressions",
          lattice["status"]=="passed" and lattice["candidate_arrays_finite_native_shape"]
          and solver["passed"] and len(solver["rows"])==5)
    check("E39_independent_RAW_Decoder_replay_12_corrected_frontend_labels",
          replay["status"]=="passed" and replay["max_corner_xy_difference_px"]==0
          and replay["max_image_statistics_difference"]==0 and replay["all_corner_valid_identical"])
    refit=read_json(frontend_root/"sources/intrinsic_refit/validation.json")
    refit_summary=read_json(frontend_root/"sources/intrinsic_refit/study_summary.json")
    check("E39_400_train_only_KT_2080_independently_recomputed_point_packets",
          refit["status"]=="passed" and not refit_summary["pending_datasets"]
          and refit_summary["independent_SL_reference_frames"]==130
          and sum(r["model_count"] for r in refit["datasets"])==400
          and sum(r["saved_point_packets_recomputed"] for r in refit["datasets"])==2080
          and all(r["source_train_test_overlaps"]==0 and r["maximum_Z_MAE_recalculation_difference_mm"]==0
                  and r["source_identity_max_norm_px"]==0 for r in refit["datasets"]))
    angular=read_json(frontend_root/"angular_common/summary.json")
    within=read_json(frontend_root/"angular_common/within_variant/summary.json")
    angular_validation=read_json(frontend_root/"angular_common/validation.json")
    check("E39_angular_range_both_shared_and_per_variant_fixed_points",
          angular["counts"]["frames"]==389 and angular["counts"]["requested_points"]==175182
          and angular["counts"]["global_common_points"]==15819
          and within["counts"]["frames"]==389 and within["counts"]["variant_frame_rows"]==389*12
          and angular_validation["status"]=="passed" and angular_validation["root_same_point_mask_rows_compared"]==16320
          and angular_validation["saved_fit_vs_root_summary_coefficient_max_difference"]==0)
    gain=read_json(frontend_root/"scene_annex/raw_first_gain_metadata_repair.json")
    check("E39_annex_actual_gain_metadata_corrected_without_image_change",
          gain["image_outputs_unchanged"] and len(gain["rows"])==214)
    check("E39_0319_White_only_not_geometry_scope",
          "20260319" in by_id["E39"]["check_batch_scopes"]["white_mla"]
          and "20260319" not in by_id["E39"]["check_batch_scopes"]["kd"])
    refine_root = RUNS_ROOT / 'calibration/20261010_mla_refinement_e40'
    refined = read_json(refine_root / "synthesis/validation.json")
    check("E40_389_RAW_142_checker_247_scene_saved_MAE_recalculation",
          refined["passed"] and refined["counts"] == dict(frames=389, checker_frames=142, real_frames=247)
          and refined["no_scene_fit_verified"]
          and all(r["maximum_depth_MAE_difference_mm"] == 0 and r["maximum_depth_mask_count_difference"] == 0 for r in refined["batches"]))
    refined_KT = read_json(refine_root / "eval/intrinsic/validation.json")
    check("E40_train_only_KT_native_SL_point_packets",
          refined_KT["status"] == "passed" and len(refined_KT["datasets"]) == 5
          and all(r["train_test_overlaps"] == 0 and r["physical_source_center_identity_max_px"] == 0 for r in refined_KT["datasets"]))
    check("E40_0319_White_only_and_no_production_promotion",
          "20260319" in by_id["E40"]["check_batch_scopes"]["white_mla"]
          and "20260319" not in by_id["E40"]["check_batch_scopes"]["kd"])
    components_root = RUNS_ROOT / 'calibration/20261010_mla_components_e41'
    components = read_json(components_root / "synthesis/validation.json")
    component_QA = read_json(components_root / "validation/final_validation.json")
    check("E41_six_candidates_389_RAW_full_geometry_independently_recomputed",
          components["passed"] and components["counts"] == dict(frames=389, checker_frames=142, real_frames=247)
          and components["no_scene_fit_verified"] and component_QA["status"] == "passed"
          and component_QA["actual_packets"] == 389 and not component_QA["missing_packets"]
          and component_QA["evaluated_outputs"]["status"] == "passed"
          and component_QA["evaluated_outputs"]["totals"] == dict(
              actual_observation_frames=389, method_state_support_frame_rows_recomputed=17116,
              photo_diagnostic_rows=8558, coverage_rows=4668, fit_parameter_rows=300,
              shared_training_corner_count=12461)
          and component_QA["paired_statistics"]["status"] == "passed")
    component_KT = component_QA["intrinsic_outputs"]
    check("E41_350_train_only_KT_1820_native_SL_point_packets",
          component_KT["status"] == "passed" and component_KT["total_trainfold_KT_models"] == 350
          and component_KT["total_point_packets_recomputed"] == 1820
          and all(r["train_test_overlaps"] == 0 and r["source_roster_errors"] == 0
                  and r["maximum_Z_MAE_or_bias_difference_mm"] == 0
                  and r["maximum_mask_point_count_difference"] == 0 for r in component_KT["datasets"]))
    solver = read_json(components_root / "solver/summary.json")
    check("E41_opt_in_solver_real25_problems_speed_and_same_inverse_support",
          solver["actual_field_problems"] == 25 and solver["source_observation_frame_comparisons"] == 1945
          and len(solver["per_problem_timing_rows"]) == 200
          and round(solver["median_per_problem_speed_ratio"], 2) == 3.95
          and solver["total_positive_inverse_mask_disagreements"] == 0
          and not solver["unstable_cases"] and not solver["production_or_original_writes"])
    check("E41_0319_White_only_components_exist_without_production_promotion",
          "20260319" in by_id["E41"]["check_batch_scopes"]["white_mla"]
          and "20260319" not in by_id["E41"]["check_batch_scopes"]["kd"]
          and (REPO / "algorithms/raw_calib/mla_grid_components.py").is_file()
          and (REPO / "algorithms/robust_linear.py").is_file())
    phase_root=RUNS_ROOT / 'calibration/20261010_mla_phase_e42'
    phase=read_json(phase_root/"synthesis/validation.json")
    phase_QA=read_json(phase_root/"validation/final_validation.json")
    check("E42_389_source_packets_14004_geometry_250_parameters",
          phase["passed"] and phase["counts"]==dict(frames=389,checker_frames=142,real_frames=247)
          and phase_QA["status"]=="passed" and phase_QA["actual_packets"]==389
          and phase_QA["complete_requested_roster"] and not phase_QA["missing_packets"]
          and phase_QA["evaluated_outputs"]["totals"]==dict(
              actual_observation_frames=389,method_state_support_frame_rows_recomputed=14004,
              photo_diagnostic_rows=7002,coverage_rows=3890,fit_parameter_rows=250,shared_training_corner_count=12457)
          and phase_QA["paired_statistics"]["status"]=="passed")
    check("E42_300_train_only_KT_1560_native_SL_point_packets",
          phase_QA["intrinsic_outputs"]["status"]=="passed"
          and phase_QA["intrinsic_outputs"]["total_trainfold_KT_models"]==300
          and phase_QA["intrinsic_outputs"]["total_point_packets_recomputed"]==1560)
    check("E42_0319_White_only_and_original_continuous_component_available",
          "20260319" in by_id["E42"]["check_batch_scopes"]["white_mla"]
          and "20260319" not in by_id["E42"]["check_batch_scopes"]["kd"]
          and (REPO/"algorithms/raw_calib/mla_continuous.py").is_file())
    holdout_root=RUNS_ROOT / 'calibration/20261010_mla_holdouts_e43'
    holdout=read_json(holdout_root/"validation.json")
    holdout_summary=read_json(holdout_root/"summary.json")
    check("E43_55_grouped_fits_same_reference_not_new_KT",
          holdout["status"]=="passed" and holdout_summary["actual_split_fits"]==55
          and not holdout_summary["fit_failures"] and not holdout_summary["original_or_production_writes"]
          and "kd" not in by_id["E43"]["checks"])
    check("E43_3143_point_packets_12572_frame_rows_and_exact_index5_regression",
          sum(r["saved_detail_packets_recomputed"] for r in holdout["independent_point_packet_validation"])==3143
          and sum(r["frame_rows_recomputed"] for r in holdout["independent_point_packet_validation"])==12572
          and all(r["MAE_bias_max_abs_recalculation_mm"]==0 and r["mask_or_inverse_count_errors"]==0
                  and r["train_test_source_overlaps"]==0 and r["duplicate_primary_checker_frames"]==0
                  for r in holdout["independent_point_packet_validation"])
          and sum(r["index5_checked_checker_state_rows"] for r in holdout["index5_regression"])==284
          and all(r["maximum_metric_difference"]==0 and r["maximum_AC_field_parameter_difference"]==0
                  for r in holdout["index5_regression"]))
    local_root = RUNS_ROOT / 'calibration/20261010_mla_local_joint_e44'
    local = read_json(local_root/"synthesis/validation.json")
    local_QA = read_json(local_root/"validation/final_validation.json")
    check("E44_three_local_candidates_389_RAW_7780_geometry_rows",
          local["passed"] and local["counts"]==dict(frames=389,checker_frames=142,real_frames=247,
              geometry_rows=7780,photo_rows=3890,coverage_rows=2334,index5_parameter_rows=150)
          and local_QA["status"]=="passed" and local_QA["actual_packets"]==389
          and local_QA["complete_requested_roster"] and not local_QA["missing_packets"]
          and local_QA["evaluated_outputs"]["totals"]==dict(actual_observation_frames=389,
              method_state_support_frame_rows_recomputed=7780,photo_diagnostic_rows=3890,
              coverage_rows=2334,fit_parameter_rows=150,shared_training_corner_count=12460)
          and local_QA["paired_statistics"]["status"]=="passed")
    check("E44_200_train_only_KT_1040_nativeSL_point_packets",
          local_QA["intrinsic_outputs"]["status"]=="passed"
          and local_QA["intrinsic_outputs"]["total_trainfold_KT_models"]==200
          and local_QA["intrinsic_outputs"]["total_point_packets_recomputed"]==1040)
    local_joint = read_json(local_root/"joint/summary.json")
    local_point = local_joint["point_validation"]
    local_regression = local_joint["standard_index5_regression"]
    check("E44_55_train_only_profiles_3143_packets_75432_rows",
          local_joint["counts"]["successful_split_folds"]==55
          and local_joint["counts"]["geometry_fits"]==330 and local_joint["counts"]["selection_choices"]==330
          and not local_joint["fit_failures"] and local_point["status"]=="passed"
          and local_point["recomputed_saved_point_packets"]==3143 and local_point["recomputed_frame_rows"]==75432
          and local_point["MAE_bias_viewMAD_max_absolute_recalculation_difference"]==0
          and local_point["mask_inverse_or_selection_count_errors"]==0
          and local_point["train_test_source_overlaps"]==0 and local_point["duplicate_primary_checker_keys"]==0
          and not local_point["missing_primary_checker_frames"]
          and len(local_regression)==5 and all(r["status"]=="passed" for r in local_regression))
    local_index = read_json(local_root/"white/index.json")
    local_white = [read_json(Path(r["white_metadata_path"])) for r in local_index["datasets"]]
    local_ident = read_json(local_root/"identifiability/validation.json")
    check("E44_White_qualification_and_local_response_scope",
          len(local_white)==5 and sum(r["fitting_common_count"] for r in local_white)==24619
          and sum(r["source_cell_count"] for r in local_white)==24705
          and local_ident["status"]=="passed" and local_ident["saved_split_packets_checked"]==55
          and "20260319" in by_id["E44"]["check_batch_scopes"]["white_mla"]
          and "20260319" not in by_id["E44"]["check_batch_scopes"]["kd"])
    angular_root = RUNS_ROOT / 'calibration/20261011_angular_field_e45'
    angular = read_json(angular_root/"geometry/validation.json")
    angular_summary = read_json(angular_root/"geometry/summary.json")
    angular_modes = read_json(angular_root/"modes/summary.json")
    check("E45_310_fits_5014_packets_exact_E43_regression",
          angular["status"]=="passed" and angular_summary["counts"]["actual_model_fits"]==310
          and angular["points"]["recomputed_point_packets"]==5014
          and angular["points"]["recomputed_frame_rows"]==34604
          and angular["points"]["metric_max_difference"]==0
          and angular["points"]["mask_inverse_count_errors"]==0
          and angular["points"]["train_test_source_overlaps"]==0
          and len(angular["index5_regression"])==5
          and all(r["status"]=="passed" and r["metric_max_difference"]==0
                  and r["parameter_max_difference"]==0 for r in angular["index5_regression"]))
    check("E45_55_mode_queries_gauge_preserved_cross_angle_scope",
          angular_modes["total_frozen_split_fits"]==55
          and angular_modes["numerical_anchors"]["actual55fit_source_mask_frame_and_UV_identity_checks"]
          and angular_modes["numerical_anchors"]["actual_saved_fit_energy_identity_max_abs"]<1e-12
          and angular_modes["numerical_anchors"]["mixed_uxuy_column_max_abs"]==0
          and "kd" not in by_id["E45"]["checks"] and "white_mla" not in by_id["E45"]["checks"])
    texture_root = RUNS_ROOT / 'calibration/20261011_texture_angular_e46'
    texture = read_json(texture_root/"texture_cpu/validation.json")
    texture_summary = read_json(texture_root/"texture_cpu/summary.json")
    texture_independent = read_json(texture_root/"texture_cpu/independent_validation.json")
    spatial = read_json(texture_root/"spatial/validation.json")
    check("E46_389_sources_225_saved_fits_150_joint_optimizations",
          texture["status"]=="passed" and texture_independent["status"]=="passed"
          and texture_summary["counts"]==dict(frames=389, frame_metric_rows=7002,
              split_models=25, saved_method_fits=225, torch_optimizations=150)
          and len(texture["datasets"])==5
          and all(r["mask_count_errors"]==0 and r["train_test_overlaps"]==0
                  and r["maximum_MAE_bias_difference_mm"]==0 for r in texture["datasets"])
          and "kd" not in by_id["E46"]["checks"] and "white_mla" not in by_id["E46"]["checks"])
    texture_statistics = read_json(texture_root/"texture_cpu/statistics/summary.json")
    check("E46_640_paired_rows_and_389_same_point_effect_packets",
          texture_statistics["status"]=="passed" and not texture_statistics["torch_imported"]
          and sum(r["source_frames"] for r in texture_statistics["counts"])==389
          and all(texture_statistics[name]["matched_rows"]==320
                  and texture_statistics[name]["count_mismatches"]==0
                  and texture_statistics[name]["missing_value_mismatches"]==0
                  and all(v==0 for v in texture_statistics[name]["maximum_absolute_differences"].values())
                  for name in ["paired_geometry_comparison","paired_photo_comparison"])
          and all(r["status"]=="passed" for r in texture_statistics["point_validation"]))
    check("E46_16_true_quadrants_5512_unique_test_points",
          spatial["status"]=="passed" and spatial["actual_scored_cases"]==16
          and spatial["actual_unique_test_points"]==5512 and spatial["per_frame_rows_recomputed"]==1278
          and spatial["training_spatial_or_source_frame_leaks"]==0
          and spatial["physical_test_point_repetitions_across_quadrants"]==0
          and spatial["mask_identity_or_count_errors"]==0
          and all(v==0 for v in spatial["numeric_max_abs_differences"].values()))
    result = {"date": "2026-10-11", "passed": not failures, "failures": failures, "checks": checks,
              "scope": "Delivery consistency only; no physical accuracy certification."}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "final_validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (frontend_root/"synthesis/delivery_validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),encoding="utf-8")
    (refine_root/"synthesis/delivery_validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),encoding="utf-8")
    (components_root/"synthesis/delivery_validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),encoding="utf-8")
    (phase_root/"synthesis/delivery_validation.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    (holdout_root/"delivery_validation.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    (local_root/"synthesis/delivery_validation.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    (angular_root/"delivery_validation.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    (texture_root/"delivery_validation.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
