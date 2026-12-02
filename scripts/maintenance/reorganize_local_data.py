"""Safe five-tier local data audit and same-volume trash-staging tool.

Defaults strictly to read-only ``--dry-run`` planning. Never modifies ``--root``
unless both ``--apply`` and ``--confirm-stage`` are explicitly supplied, and only
stages verified ``SAFE_DELETE`` targets via same-volume ``os.replace``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Iterable

DEFAULT_ROOT = Path(r"d:\BBNC\LF_calibration_v2")
DEFAULT_STAGING_DIR = Path(r"D:\BBNC\_trash_staging\20261202")
DEFAULT_RETENTION_DAYS = 14
WINDOWS_PATH_LIMIT = 240
FILE_ATTRIBUTE_REPARSE_POINT = 0x0400

SCAN_ROOTS = ("runs", "tmp", "scratch", "archive", "output", "outputs")

# 74 Registry V2 source files under runs/ (58 JSON + 16 CSV) — always protected along with ancestors.
V2_PROTECTED_RUNS_FILES: frozenset[str] = frozenset({
    "runs/calibration/20260930_corner_2x2_half_table/summary.json",
    "runs/calibration/20260930_kd_stability/summary.json",
    "runs/calibration/20261002_model_2x2_column/summary.json",
    "runs/calibration/20261005_0526_2_corner_field/summary.json",
    "runs/calibration/20261005_cross_family_modes/per_batch_modes.csv",
    "runs/calibration/20261005_distance_trend_attribution/e16_2_variants.csv",
    "runs/calibration/20261005_distance_trend_attribution/summary.json",
    "runs/calibration/20261007_0319_detect_anchor/anchor_check.json",
    "runs/calibration/20261007_20260524_corner_field/paired_dspace_vs_prefield.json",
    "runs/calibration/20261007_20260524_corner_field/summary.json",
    "runs/calibration/20261007_20260526_corner_field/paired_dspace_vs_prefield.json",
    "runs/calibration/20261007_20260526_corner_field/summary.json",
    "runs/calibration/20261007_frontend_line/summary.json",
    "runs/calibration/20261007_residual_structure_4family/summary.json",
    "runs/calibration/20261007_sampling_semantics/summary.json",
    "runs/calibration/20261007_sl_only_native/per_group.csv",
    "runs/calibration/20261007_sl_only_native/summary.json",
    "runs/calibration/20261008_20250903_corner_field/paired_dspace_vs_prefield.json",
    "runs/calibration/20261008_20260319_corner_field/paired_dspace_vs_prefield.json",
    "runs/calibration/20261008_detect_family_predict/20250903/summary.json",
    "runs/calibration/20261008_detect_family_predict/20260319/summary.json",
    "runs/calibration/20261009_deploy_history_validation/summary.json",
    "runs/calibration/20261009_deploy_remaining_sessions/summary.json",
    "runs/calibration/20261009_historical_corner_expansion/depth_holdout/family_comparison.csv",
    "runs/calibration/20261009_historical_corner_expansion/family_comparison.csv",
    "runs/calibration/20261009_historical_corner_expansion/production37_comparison.csv",
    "runs/calibration/20261009_historical_corner_expansion/split_pressure_comparison.csv",
    "runs/calibration/20261009_historical_field_asset_identity/20251222_strict_source_boundaries.json",
    "runs/calibration/20261009_historical_field_asset_identity/20260524_strict_source_boundaries.json",
    "runs/calibration/20261009_historical_field_asset_identity/20260526_2_strict_source_boundaries.json",
    "runs/calibration/20261009_historical_field_asset_identity/20260526_strict_source_boundaries.json",
    "runs/calibration/20261009_historical_field_asset_identity/asset_manifest.json",
    "runs/calibration/20261009_historical_field_asset_identity/main_chain_identity_per_frame.csv",
    "runs/calibration/20261009_historical_field_asset_identity/main_chain_results.json",
    "runs/calibration/20261009_historical_field_asset_identity/summary.json",
    "runs/calibration/20261009_historical_field_asset_identity/ubuntu_numeric_copy_checks.json",
    "runs/calibration/20261009_historical_forward_curve_check/summary.json",
    "runs/calibration/20261009_historical_frontend_checks/raw_asset_metrics.csv",
    "runs/calibration/20261009_historical_intrinsic_models/intrinsic_model_summary.csv",
    "runs/calibration/20261009_historical_tof_checks/per_frame.csv",
    "runs/calibration/20261009_historical_tof_checks/summary.json",
    "runs/calibration/20261009_history_model_batch/comparison/summary.json",
    "runs/calibration/20261009_history_model_batch/comparison_intensity/summary.json",
    "runs/calibration/20261009_history_model_batch/comparison_p999/summary.json",
    "runs/calibration/20261009_history_model_batch/depth3/summary.json",
    "runs/calibration/20261009_history_model_batch/depth3_p999/summary.json",
    "runs/calibration/20261009_history_model_batch/eval_p999/summary.json",
    "runs/calibration/20261009_history_model_batch/summary.json",
    "runs/calibration/20261009_history_model_batch/summary_complete.json",
    "runs/calibration/20261009_lf_only_angular_checks/frame_metrics.csv",
    "runs/calibration/20261009_lf_only_angular_checks/legacy_virtual_camera_kd_summary.json",
    "runs/calibration/20261009_lf_only_angular_checks/psf_summary.json",
    "runs/calibration/20261009_lf_only_angular_checks/summary.json",
    "runs/calibration/20261009_lf_only_angular_checks/wide_summary.json",
    "runs/calibration/20261009_natural_texture_e38/all_checker/full_checker/summary.json",
    "runs/calibration/20261009_natural_texture_e38/discussion_summary.json",
    "runs/calibration/20261009_natural_texture_e38/transfer/results.json",
    "runs/calibration/20261009_sl_native_residual_all_history/summary.json",
    "runs/calibration/20261009_texture_sl_e37/summary.json",
    "runs/calibration/20261009_unclassified_reconciliation/2d_kd_summary.json",
    "runs/calibration/20261009_unclassified_reconciliation/root_reconciliation_updates.json",
    "runs/calibration/20261009_unclassified_reconciliation/summary.json",
    "runs/calibration/20261010_flatfield_lattice_e39/synthesis/summary.json",
    "runs/calibration/20261010_mla_components_e41/synthesis/summary.json",
    "runs/calibration/20261010_mla_holdouts_e43/paired_checker.csv",
    "runs/calibration/20261010_mla_holdouts_e43/summary.json",
    "runs/calibration/20261010_mla_local_joint_e44/synthesis/summary.json",
    "runs/calibration/20261010_mla_local_joint_e44/white/summary.json",
    "runs/calibration/20261010_mla_phase_e42/synthesis/summary.json",
    "runs/calibration/20261010_mla_refinement_e40/synthesis/summary.json",
    "runs/calibration/20261011_texture_angular_e46/spatial/results.csv",
    "runs/calibration/20261011_texture_angular_e46/texture_cpu/all_results.csv",
    "runs/calibration/20261011_texture_angular_e46/texture_cpu/paired.csv",
    "runs/mer3_7x7_20261012_center_validation/theory_comparison/inner_cross_theory_comparison.json",
})

# Exact file carve-out cited by docs/pipeline/asset_contracts.md:77.
EXACT_PROTECTED_FILES: frozenset[str] = frozenset({
    "tmp/lfdisp_causes/summary_pred_old_new.txt",
})

# ER-16 protected tree.
ER16_PROTECTED_TREES: frozenset[str] = frozenset({
    "runs/mars65_20261015_apertures",
})

# Cross-repo LFdisp_nl live files (NEVER SAFE_DELETE).
CROSS_REPO_LFDISP_NL_DIRS: frozenset[str] = frozenset({
    "tmp/lfdisp_nlsynth",
    "tmp/dl_pbrt",
    "tmp/dl_objaverse",
    "tmp/dl_merl",
    "tmp/mt_ext",
    "tmp/dl_rii",
    "tmp/dl_pb",
    "tmp/dl_meta",
    "tmp/mla13_artifact_ft_review",
    "tmp/nl_render_takeover",
})

# Active Nov 30-Dec 02 directories + retained KEEP_IN_PLACE subdirs.
ACTIVE_KEEP_IN_PLACE_DIRS: frozenset[str] = frozenset({
    "runs/20261201_dual_analysis",
    "runs/20261202_turbulence_obs",
    "runs/mars65_20261015_apertures",
    "runs/20261129_raw_domain_mle_100m",
    "runs/20261202_expAB_9x9_analysis",
    "runs/20261127_forward_model_100m",
    "runs/20261125_200mm_calib",
    "runs/20261129_degradation_operator",
    "runs/20261201_9x9_unified_analysis",
    "runs/mer3_7x7_20261012_center_validation",
    "runs/20261126_circle_lidar",
    "runs/20261127_focus_zoom_scan_30m",
    "runs/20261127_4f_100m",
    "runs/20261201_pupil_white_9x9",
    "runs/20261201_4f_9x9_b1",
    "runs/20261202_expA_rgb_white_9x9",
    "runs/20261130_board2_fov_lidar_30m",
    "runs/20261130_corridor_range_45m_9x9",
    "runs/20261130_corridor_range_45m",
    "runs/20261202_expB_pupil_edge_9x9",
    "runs/20261130_9x9_qa",
    "runs/print_targets_20261129",
    "runs/20261130_board2_fov_lidar_30m_9x9",
    "runs/20261201_dark_9x9_pla_cap",
    "runs/20261125_lidar_gantry",
    "runs/20261130_board3_main_30m_9x9",
    "runs/20261130_board3_main_30m",
    "runs/20261130_board2_quad_30m_9x9",
    "runs/20261130_board2_quad_30m",
    "runs/20261130_white_matrix_9x8_9x9",
    "runs/20261130_white_matrix_9x8",
    "runs/20261130_board3_rot90_30m_9x9",
    "runs/20261130_board3_rot90_30m",
    "archive/field_disparity_analysis",
    "archive/bad_pixel_and_defect_review",
    "archive/checkerboard_matlab_checks",
    "archive/center_lattice_raw_calib",
    "archive/remap_preprocess",
    "archive/white_balance",
    "archive/experiments_202605",
    "archive/misc_probe_tools",
    "archive/optical_checkerboard_simulation",
    "archive/cra_simulation",
    "archive/inspection_utilities",
    "outputs/v7-pla-print",
    "outputs/lens-cap-70-200e-pla",
    "outputs/v7-assembly-review",
    "outputs/am5n-l-bracket-v3",
    "outputs/v7-c2-8mm-collar",
    "outputs/calibration-boards",
})

MERGE_OR_RENAME_DIRS: frozenset[str] = frozenset({
    "runs/mer3_20261015",
    "runs/mer3_20261015_2",
    "output/pdf",
    "outputs/p16gen2_color_20261110",
    "outputs/01a16264-7c8a-7332-91f1-e96782515731",
})

COLD_ARCHIVE_DIRS: frozenset[str] = frozenset({
    "runs/calibration",
    "runs/20261020_recalibration",
    "runs/mer3_white_timeseries_20261116",
    "runs/mer3_7x7_20261116",
    "runs/mer3_7x7_20261010",
    "runs/20261019_circle_disparity",
    "runs/mer3_7x7_20261110",
    "runs/presentation_demo",
    "runs/mer3_7x7_20261012_batch",
    "runs/lf_synth_viewer",
    "runs/mer3_7x7_20261012_pupil_mask",
    "runs/mer3_7x7_20261012_aperture",
    "runs/20261020_live_validation",
    "runs/20261022_13x13_mla_reanalysis",
    "runs/20261022_13x13_evidence_audit",
    "runs/mer3_20261015_angular",
    "runs/zproj_cleaned",
    "runs/mer3_mla_surface",
    "runs/20261021_13x13_white_mixing",
    "runs/20261021_circle_centroid_longrange",
    "runs/20261021_circle_centroid_p1",
    "runs/20261021_centroid_field_loao",
    "scratch/raw_20260604_valid",
    "scratch/slope_20251222_white_valid",
    "scratch/online_interp_1222",
    "scratch/inspect_00015",
    "scratch/photometric_ablation_20260529",
    "scratch/photometric_candidates_fixed_field_heldout",
    "scratch/photometric_smoke_fixed_field",
    "scratch/agy_photo_refine_uncertain_review",
    "scratch/codex_spark_visual_qa",
    "scratch/field_calib_rerun_fixed_mad",
    "scratch/semantic_mask_pilot",
    "scratch/agy_real_visual_qa",
    "scratch/psf_center_find",
    "scratch/center_calib_ab_20251222",
    "scratch/psf_depth_shape_analysis",
    "scratch/psf_spot_zoom",
    "scratch/agy_lambertian_subset_review",
    "scratch/field_calib_residual_reject_test",
})

# Exact SAFE_DELETE .tar carve-outs inside active runs/20261201_dual_analysis/cache/.
SAFE_DELETE_TAR_CARVE_OUTS: dict[str, str] = {
    "runs/20261201_dual_analysis/cache/chunk1_white_atlas_lidar_meta.tar": (
        "Redundant .tar archive in active dual_analysis cache (SHA-256 parity 194/194 verified)"
    ),
    "runs/20261201_dual_analysis/cache/chunk2_raw_rois_13x13.tar": (
        "Redundant .tar archive in active dual_analysis cache (SHA-256 parity 219/219 verified)"
    ),
    "runs/20261201_dual_analysis/cache/chunk2_raw_rois_9x9.tar": (
        "Redundant .tar archive in active dual_analysis cache (SHA-256 parity 216/216 verified)"
    ),
}

# SAFE_DELETE directories (protected children/tracked files always override).
SAFE_DELETE_DIRS: dict[str, tuple[str, bool]] = {
    # rel_path -> (reason, require_empty)
    "tmp/lfdisp_causes": (
        "Unreferenced LFdisp mask-validity binary cache (preserving summary_pred_old_new.txt carve-out)",
        False,
    ),
    "tmp/mer3_20261116_check": ("Unreferenced local MER3 check scratch", False),
    "tmp/lfdisp_research": ("Unreferenced Nov 19 LFdisp architecture survey scratch", False),
    "tmp/a1003_disk_20261125": ("Unreferenced A1003 disk check scratch", False),
    "tmp/pytest_mer3_timeseries_final": ("Unreferenced pytest MER3 timeseries scratch", False),
    "tmp/pytest_mer3_timeseries_v2": ("Unreferenced pytest MER3 timeseries scratch", False),
    "tmp/pytest_mer3_timeseries_v3": ("Unreferenced pytest MER3 timeseries scratch", False),
    "tmp/pytest_mer3_timeseries": ("Unreferenced pytest MER3 timeseries scratch", False),
    "tmp/mer3_warm_raw_reference": ("Unreferenced MER3 warm raw check scratch", False),
    "scratch/agy_real_center_visual_qa": ("Empty legacy scratch directory", True),
    "scratch/slope_20251222_white": ("Empty legacy scratch directory", True),
    "archive/diagnostics_202605": (
        "Untracked outputs inside archive/diagnostics_202605 (git-tracked files preserved)",
        False,
    ),
    "archive/debug_probes_202605": (
        "Untracked outputs inside archive/debug_probes_202605 (git-tracked files preserved)",
        False,
    ),
    "archive/pointboard_probe": (
        "Untracked outputs inside archive/pointboard_probe (git-tracked files preserved)",
        False,
    ),
}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


def format_gib(nbytes: int) -> str:
    return f"{nbytes / (1024 ** 3):.4f} GiB"


def norm_rel(path: str | Path) -> str:
    return str(path).replace("\\", "/").strip("/")


def is_reparse_point(path: Path) -> bool:
    try:
        if os.path.islink(path):
            return True
        st = os.lstat(path)
        return bool(getattr(st, "st_file_attributes", 0) & FILE_ATTRIBUTE_REPARSE_POINT)
    except OSError:
        return False


def _ancestors(rel_paths: Iterable[str]) -> set[str]:
    out: set[str] = set()
    for p in rel_paths:
        parts = norm_rel(p).split("/")
        for idx in range(1, len(parts)):
            out.add("/".join(parts[:idx]))
    return out


def _matches_tree(rel_path: str, trees: Iterable[str]) -> str | None:
    rel = norm_rel(rel_path)
    for t in trees:
        if rel == t or rel.startswith(t + "/"):
            return t
    return None


def load_git_tracked_files(root: Path) -> set[str]:
    if not (root / ".git").exists():
        return set()
    res = subprocess.run(
        ["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root), "ls-files", "-z"],
        capture_output=True,
        check=False,
    )
    if res.returncode != 0:
        return set()
    raw_items = res.stdout.split(b"\x00")
    return {norm_rel(item.decode("utf-8", errors="replace")) for item in raw_items if item}


def same_volume(path_a: Path, path_b: Path) -> bool:
    abs_a = Path(os.path.abspath(path_a))
    abs_b = Path(os.path.abspath(path_b))
    drv_a = os.path.splitdrive(str(abs_a))[0].lower()
    drv_b = os.path.splitdrive(str(abs_b))[0].lower()
    if drv_a != drv_b:
        return False

    def _existing_dev(p: Path) -> int | None:
        cur = p
        while True:
            if cur.exists():
                try:
                    return os.stat(cur).st_dev
                except OSError:
                    return None
            if cur.parent == cur:
                return None
            cur = cur.parent

    dev_a = _existing_dev(abs_a)
    dev_b = _existing_dev(abs_b)
    if dev_a is not None and dev_b is not None:
        return dev_a == dev_b
    return True


def _snapshot_tree_stats(root: Path, dir_path: Path, skipped_reparse: list[str]) -> tuple[int, int, dict[str, tuple[int, int]]]:
    """Walk dir_path without following reparse points and return (bytes, files, snapshots)."""
    total_bytes = 0
    file_count = 0
    snapshots: dict[str, tuple[int, int]] = {}
    stack = [dir_path]
    while stack:
        cur = stack.pop()
        if is_reparse_point(cur):
            skipped_reparse.append(cur.relative_to(root).as_posix())
            continue
        try:
            with os.scandir(cur) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError:
            continue
        for entry in entries:
            ep = Path(entry.path)
            rel = ep.relative_to(root).as_posix()
            if is_reparse_point(ep):
                skipped_reparse.append(rel)
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(ep)
                elif entry.is_file(follow_symlinks=False):
                    st = os.lstat(ep)
                    total_bytes += st.st_size
                    file_count += 1
                    snapshots[rel] = (st.st_size, st.st_mtime_ns)
            except OSError:
                continue
    return total_bytes, file_count, snapshots


def _classify_top_dir(rel_dir: str) -> str:
    if rel_dir in CROSS_REPO_LFDISP_NL_DIRS:
        return "CROSS_REPO_LFDISP_NL"
    if rel_dir in SAFE_DELETE_DIRS:
        return "SAFE_DELETE"
    if rel_dir in MERGE_OR_RENAME_DIRS:
        return "MERGE_OR_RENAME"
    if rel_dir in COLD_ARCHIVE_DIRS:
        return "COLD_ARCHIVE"
    if rel_dir in ACTIVE_KEEP_IN_PLACE_DIRS:
        return "KEEP_IN_PLACE"
    return "KEEP_IN_PLACE"


def build_plan(
    root: Path,
    staging_dir: Path = DEFAULT_STAGING_DIR,
    *,
    extra_protected: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Scan ``root`` read-only and build a safe 5-tier cleanup plan."""
    root = Path(os.path.abspath(root))
    staging_dir = Path(os.path.abspath(staging_dir))
    staging_payload = staging_dir / "payload"
    scan_started = utc_now()

    tracked_files = load_git_tracked_files(root)
    extra_set = {norm_rel(p) for p in (extra_protected or ())}
    protected_exact_files = set(EXACT_PROTECTED_FILES) | set(V2_PROTECTED_RUNS_FILES) | tracked_files | extra_set
    protected_trees = set(ER16_PROTECTED_TREES) | set(CROSS_REPO_LFDISP_NL_DIRS)
    protected_ancestors = _ancestors(protected_exact_files) | _ancestors(protected_trees)

    skipped_reparse: list[str] = []
    protected_preserved: list[dict[str, str]] = []
    conflicts: list[dict[str, Any]] = []
    long_path_warnings: list[dict[str, Any]] = []

    root_summaries: dict[str, dict[str, Any]] = {}
    tier_totals: dict[str, dict[str, Any]] = {
        t: {"dirs": 0, "logical_bytes": 0, "logical_files": 0, "items": []}
        for t in ("SAFE_DELETE", "CROSS_REPO_LFDISP_NL", "MERGE_OR_RENAME", "COLD_ARCHIVE", "KEEP_IN_PLACE")
    }

    # 1. Scan all 6 roots for logical sizes, reparse skipping, and top-level tier totals.
    for top_name in SCAN_ROOTS:
        top_path = root / top_name
        if not top_path.exists():
            continue
        if is_reparse_point(top_path):
            skipped_reparse.append(top_name)
            continue
        top_bytes = 0
        top_files = 0
        top_tracked = 0
        try:
            with os.scandir(top_path) as it:
                children = sorted(it, key=lambda e: e.name)
        except OSError:
            children = []
        for entry in children:
            ep = Path(entry.path)
            rel = ep.relative_to(root).as_posix()
            if is_reparse_point(ep):
                skipped_reparse.append(rel)
                continue
            if entry.is_dir(follow_symlinks=False):
                b, fc, snaps = _snapshot_tree_stats(root, ep, skipped_reparse)
                top_bytes += b
                top_files += fc
                top_tracked += sum(1 for fp in snaps if fp in tracked_files)
                tier = _classify_top_dir(rel)
                tier_totals[tier]["dirs"] += 1
                tier_totals[tier]["logical_bytes"] += b
                tier_totals[tier]["logical_files"] += fc
                tier_totals[tier]["items"].append({
                    "rel_path": rel,
                    "logical_bytes": b,
                    "logical_files": fc,
                })
            elif entry.is_file(follow_symlinks=False):
                st = os.lstat(ep)
                top_bytes += st.st_size
                top_files += 1
                if rel in tracked_files:
                    top_tracked += 1

        root_summaries[top_name] = {
            "logical_bytes": top_bytes,
            "logical_gib": round(top_bytes / (1024 ** 3), 4),
            "logical_files": top_files,
            "tracked_files": top_tracked,
        }

    # 2. Plan SAFE_DELETE candidates while enforcing strict protection precedence.
    planned_stage_items: list[dict[str, Any]] = []
    file_snapshots_for_recheck: list[tuple[str, Path, int, int]] = []

    def _record_protected(rel: str, reason: str) -> None:
        protected_preserved.append({"rel_path": rel, "reason": reason})

    def _plan_safe_dir_recursive(rel_dir: str, reason: str, require_empty: bool) -> None:
        dir_abs = root / rel_dir
        if not dir_abs.exists():
            return
        if is_reparse_point(dir_abs):
            if rel_dir not in skipped_reparse:
                skipped_reparse.append(rel_dir)
            return
        if not dir_abs.is_dir():
            return

        # Pre-check whether any protected tree/file/reparse exists under dir_abs.
        _, _, snaps = _snapshot_tree_stats(root, dir_abs, [])
        has_reparse = False
        reparse_ancestors: set[str] = set()
        # Detect any immediate or nested reparse points inside dir_abs.
        stack = [dir_abs]
        while stack:
            cur = stack.pop()
            try:
                with os.scandir(cur) as it:
                    for entry in it:
                        ep = Path(entry.path)
                        r = ep.relative_to(root).as_posix()
                        if is_reparse_point(ep):
                            has_reparse = True
                            if r not in skipped_reparse:
                                skipped_reparse.append(r)
                            reparse_ancestors |= _ancestors([r])
                        elif entry.is_dir(follow_symlinks=False):
                            stack.append(ep)
            except OSError:
                continue

        if require_empty and (snaps or has_reparse):
            _record_protected(rel_dir, "Expected empty scratch directory is non-empty; kept in place")
            return

        blocking_in_dir = [
            fp
            for fp in snaps
            if fp in protected_exact_files or _matches_tree(fp, protected_trees) is not None
        ]
        # Also block if rel_dir itself is a protected tree or protected ancestor.
        if (
            rel_dir not in protected_trees
            and rel_dir not in protected_ancestors
            and not blocking_in_dir
            and not has_reparse
            and rel_dir not in reparse_ancestors
        ):
            total_b = sum(s[0] for s in snaps.values())
            planned_stage_items.append({
                "rel_path": rel_dir,
                "original_path": str(dir_abs),
                "staged_path": str(staging_payload / rel_dir),
                "item_type": "dir",
                "size_bytes": total_b,
                "file_count": len(snaps),
                "tier": "SAFE_DELETE",
                "reason": reason,
            })
            for fp, (sz, mns) in snaps.items():
                file_snapshots_for_recheck.append((rel_dir, root / fp, sz, mns))
            return

        # Otherwise descend and stage only unprotected files / pure-safe subdirectories.
        for fp in blocking_in_dir:
            if fp in tracked_files:
                _record_protected(fp, "git-tracked file")
            elif fp in V2_PROTECTED_RUNS_FILES:
                _record_protected(fp, "registry_check V2 dependency")
            elif fp in EXACT_PROTECTED_FILES:
                _record_protected(fp, "exact file carve-out")
            else:
                _record_protected(fp, "protected path/tree")

        local_protected_ancestors = protected_ancestors | reparse_ancestors | _ancestors(blocking_in_dir)

        def _walk_children(cur_rel: str) -> None:
            cur_abs = root / cur_rel
            try:
                with os.scandir(cur_abs) as it:
                    entries = sorted(it, key=lambda e: e.name)
            except OSError:
                return
            for entry in entries:
                ep = Path(entry.path)
                r = ep.relative_to(root).as_posix()
                if is_reparse_point(ep):
                    if r not in skipped_reparse:
                        skipped_reparse.append(r)
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if r in protected_trees:
                        _record_protected(r, "protected tree")
                        continue
                    if r in local_protected_ancestors:
                        _walk_children(r)
                    else:
                        b, fc, sub_snaps = _snapshot_tree_stats(root, ep, skipped_reparse)
                        planned_stage_items.append({
                            "rel_path": r,
                            "original_path": str(ep),
                            "staged_path": str(staging_payload / r),
                            "item_type": "dir",
                            "size_bytes": b,
                            "file_count": fc,
                            "tier": "SAFE_DELETE",
                            "reason": reason,
                        })
                        for fp, (sz, mns) in sub_snaps.items():
                            file_snapshots_for_recheck.append((r, root / fp, sz, mns))
                elif entry.is_file(follow_symlinks=False):
                    if r in protected_exact_files or _matches_tree(r, protected_trees) is not None:
                        continue
                    st = os.lstat(ep)
                    planned_stage_items.append({
                        "rel_path": r,
                        "original_path": str(ep),
                        "staged_path": str(staging_payload / r),
                        "item_type": "file",
                        "size_bytes": st.st_size,
                        "file_count": 1,
                        "tier": "SAFE_DELETE",
                        "reason": reason,
                    })
                    file_snapshots_for_recheck.append((r, ep, st.st_size, st.st_mtime_ns))

        _walk_children(rel_dir)

    for rel_dir, (reason, req_empty) in SAFE_DELETE_DIRS.items():
        if _matches_tree(rel_dir, protected_trees) is not None:
            _record_protected(rel_dir, "protected tree overrides SAFE_DELETE")
            continue
        _plan_safe_dir_recursive(rel_dir, reason, req_empty)

    # 3. Evaluate the 3 exact .tar carve-outs inside active runs/20261201_dual_analysis/cache/.
    for tar_rel, reason in SAFE_DELETE_TAR_CARVE_OUTS.items():
        tar_abs = root / tar_rel
        if not tar_abs.exists():
            continue
        if is_reparse_point(tar_abs):
            skipped_reparse.append(tar_rel)
            continue
        if tar_rel in protected_exact_files or _matches_tree(tar_rel, protected_trees) is not None:
            _record_protected(tar_rel, "protected path overrides .tar carve-out")
            continue
        if tar_abs.is_file():
            st = os.lstat(tar_abs)
            planned_stage_items.append({
                "rel_path": tar_rel,
                "original_path": str(tar_abs),
                "staged_path": str(staging_payload / tar_rel),
                "item_type": "file",
                "size_bytes": st.st_size,
                "file_count": 1,
                "tier": "SAFE_DELETE",
                "reason": reason,
            })
            file_snapshots_for_recheck.append((tar_rel, tar_abs, st.st_size, st.st_mtime_ns))

    # 4. Safety checks: case-folded collisions, path length >= 240, mid-scan changes.
    seen_dst_casefold: dict[str, str] = {}
    existing_staged_casefold: set[str] = set()
    manifest_file = staging_dir / "TRASH_MANIFEST.json"
    if manifest_file.exists():
        try:
            existing_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            for prev in existing_manifest.get("items", []):
                sp = prev.get("staged_path")
                if sp:
                    existing_staged_casefold.add(os.path.abspath(sp).casefold())
        except (OSError, ValueError):
            pass

    for item in planned_stage_items:
        dst_abs = Path(item["staged_path"])
        src_abs = Path(item["original_path"])
        dst_cf = os.path.abspath(dst_abs).casefold()
        if dst_cf in seen_dst_casefold:
            conflicts.append({
                "type": "case_collision",
                "rel_path": item["rel_path"],
                "collides_with": seen_dst_casefold[dst_cf],
                "staged_path": str(dst_abs),
            })
        else:
            seen_dst_casefold[dst_cf] = item["rel_path"]
        if dst_cf in existing_staged_casefold or dst_abs.exists():
            conflicts.append({
                "type": "destination_exists_or_case_collision",
                "rel_path": item["rel_path"],
                "staged_path": str(dst_abs),
            })

        for label, p in (("source", src_abs), ("destination", dst_abs)):
            plen = len(os.path.abspath(p))
            if plen >= WINDOWS_PATH_LIMIT:
                rec = {
                    "type": "path_too_long",
                    "side": label,
                    "rel_path": item["rel_path"],
                    "path": os.path.abspath(p),
                    "length": plen,
                    "limit": WINDOWS_PATH_LIMIT,
                }
                long_path_warnings.append(rec)
                conflicts.append(rec)

    # Check child paths inside planned directory items for >=240 length and mid-scan changes.
    for item_rel, file_abs, orig_size, orig_mtime_ns in file_snapshots_for_recheck:
        file_rel = file_abs.relative_to(root).as_posix()
        dst_file_abs = staging_payload / file_rel
        for label, p in (("source", file_abs), ("destination", dst_file_abs)):
            plen = len(os.path.abspath(p))
            if plen >= WINDOWS_PATH_LIMIT:
                rec = {
                    "type": "path_too_long",
                    "side": label,
                    "rel_path": file_rel,
                    "parent_item": item_rel,
                    "path": os.path.abspath(p),
                    "length": plen,
                    "limit": WINDOWS_PATH_LIMIT,
                }
                long_path_warnings.append(rec)
                conflicts.append(rec)
        try:
            st_now = os.lstat(file_abs)
            if st_now.st_size != orig_size or st_now.st_mtime_ns != orig_mtime_ns:
                conflicts.append({
                    "type": "mid_scan_change",
                    "rel_path": file_rel,
                    "parent_item": item_rel,
                    "orig_size": orig_size,
                    "now_size": st_now.st_size,
                })
        except OSError:
            conflicts.append({
                "type": "mid_scan_missing",
                "rel_path": file_rel,
                "parent_item": item_rel,
            })

    scan_finished = utc_now()
    total_stage_bytes = sum(i["size_bytes"] for i in planned_stage_items)
    total_stage_files = sum(i["file_count"] for i in planned_stage_items)

    return {
        "schema_version": "1.0",
        "mode": "dry_run",
        "root": str(root),
        "staging_dir": str(staging_dir),
        "same_volume_with_staging": same_volume(root, staging_dir),
        "scan_started_utc": format_utc(scan_started),
        "scan_finished_utc": format_utc(scan_finished),
        "units_note": "1 GiB = 1,073,741,824 bytes",
        "root_summaries": root_summaries,
        "tier_totals": tier_totals,
        "safe_delete_plan": {
            "item_count": len(planned_stage_items),
            "total_bytes": total_stage_bytes,
            "total_gib": round(total_stage_bytes / (1024 ** 3), 4),
            "total_files": total_stage_files,
            "items": planned_stage_items,
        },
        "protected_preserved": protected_preserved,
        "skipped_reparse_points": sorted(set(skipped_reparse)),
        "long_path_warnings": long_path_warnings,
        "conflicts": conflicts,
    }


def _render_plan_markdown(plan: dict[str, Any]) -> str:
    sd = plan["safe_delete_plan"]
    lines = [
        "# Local Data Reorganization Plan (Dry-Run)",
        "",
        f"- **Root**: `{plan['root']}`",
        f"- **Staging Dir**: `{plan['staging_dir']}` (same volume: `{plan['same_volume_with_staging']}`)",
        f"- **Scan UTC**: `{plan['scan_started_utc']}` .. `{plan['scan_finished_utc']}`",
        f"- **Planned SAFE_DELETE**: `{sd['item_count']}` items, `{sd['total_bytes']:,}` B (`{sd['total_gib']:.4f} GiB`), `{sd['total_files']}` files",
        f"- **Protected Carve-Outs Preserved**: `{len(plan['protected_preserved'])}`",
        f"- **Skipped Reparse Points / Junctions**: `{len(plan['skipped_reparse_points'])}`",
        f"- **Conflicts**: `{len(plan['conflicts'])}`",
        "",
        "## Root Logical Sizes (Reparse Points Skipped)",
        "",
        "| Root | Logical Bytes | Logical GiB | Files | Tracked Files |",
        "|---|---:|---:|---:|---:|",
    ]
    for rk, rv in plan["root_summaries"].items():
        lines.append(
            f"| `{rk}/` | {rv['logical_bytes']:,} | {rv['logical_gib']:.4f} | {rv['logical_files']:,} | {rv['tracked_files']:,} |"
        )
    lines += [
        "",
        "## Planned SAFE_DELETE Items",
        "",
        "| Relative Path | Type | Size (B) | Files | Reason |",
        "|---|---|---:|---:|---|",
    ]
    for it in sd["items"]:
        lines.append(
            f"| `{it['rel_path']}` | {it['item_type']} | {it['size_bytes']:,} | {it['file_count']} | {it['reason']} |"
        )
    if plan["conflicts"]:
        lines += ["", "## Conflicts (Blocking Apply)", ""]
        for c in plan["conflicts"]:
            lines.append(f"- `{c}`")
    return "\n".join(lines) + "\n"


def _write_staging_readme(staging_dir: Path, manifest: dict[str, Any]) -> None:
    items = manifest.get("items", [])
    total_bytes = sum(int(i["size_bytes"]) for i in items)
    readme_lines = [
        "# LF_calibration_v2 Same-Volume Trash Staging",
        "",
        f"- **Staging Directory**: `{staging_dir}`",
        f"- **Created UTC**: `{manifest.get('created_at_utc', '')}`",
        f"- **Updated UTC**: `{manifest.get('updated_at_utc', '')}`",
        f"- **Staged Items**: `{len(items)}`",
        f"- **Total Bytes**: `{total_bytes:,}` B (`{format_gib(total_bytes)}`)",
        "",
        "## Commands",
        "",
        f"- Check status: `python scripts/maintenance/reorganize_local_data.py --staging-dir \"{staging_dir}\" --status`",
        f"- Restore all: `python scripts/maintenance/reorganize_local_data.py --staging-dir \"{staging_dir}\" --restore`",
        f"- Restore one: `python scripts/maintenance/reorganize_local_data.py --staging-dir \"{staging_dir}\" --restore --item <rel_or_orig>`",
        f"- Purge expired (dry list): `python scripts/maintenance/reorganize_local_data.py --staging-dir \"{staging_dir}\" --purge-expired`",
        f"- Purge expired (delete): `python scripts/maintenance/reorganize_local_data.py --staging-dir \"{staging_dir}\" --purge-expired --confirm-purge`",
        "",
        "## Currently Staged Items",
        "",
        "| Relative Path | Size (B) | Staged At (UTC) | Review After (UTC) | Reason |",
        "|---|---:|---|---|---|",
    ]
    for it in items:
        readme_lines.append(
            f"| `{it['rel_path']}` | {it['size_bytes']:,} | {it['staged_at_utc']} | {it['review_after_utc']} | {it['reason']} |"
        )
    (staging_dir / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")


def _load_manifest(staging_dir: Path) -> dict[str, Any]:
    mf = staging_dir / "TRASH_MANIFEST.json"
    if not mf.exists():
        return {
            "schema_version": "1.0",
            "staging_dir": str(staging_dir),
            "created_at_utc": format_utc(utc_now()),
            "updated_at_utc": format_utc(utc_now()),
            "items": [],
            "history": [],
        }
    return json.loads(mf.read_text(encoding="utf-8"))


def _save_manifest(staging_dir: Path, manifest: dict[str, Any]) -> None:
    staging_dir.mkdir(parents=True, exist_ok=True)
    manifest["updated_at_utc"] = format_utc(utc_now())
    tmp_path = staging_dir / f".TRASH_MANIFEST.{os.getpid()}.tmp"
    tmp_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, staging_dir / "TRASH_MANIFEST.json")
    _write_staging_readme(staging_dir, manifest)


def apply_staging(
    root: Path,
    staging_dir: Path,
    retention_days: int = DEFAULT_RETENTION_DAYS,
    *,
    now: datetime | None = None,
    extra_protected: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Move planned SAFE_DELETE targets to ``staging_dir`` via same-volume ``os.replace``."""
    root = Path(os.path.abspath(root))
    staging_dir = Path(os.path.abspath(staging_dir))
    if not same_volume(root, staging_dir):
        raise RuntimeError(
            f"Refusing cross-volume move: root={root} and staging_dir={staging_dir} are on different volumes."
        )

    plan = build_plan(root, staging_dir, extra_protected=extra_protected)
    if plan["conflicts"]:
        raise RuntimeError(f"Refusing to stage due to {len(plan['conflicts'])} conflict(s): {plan['conflicts'][0]}")

    staging_dir.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest(staging_dir)
    staged_at = (now or utc_now()).astimezone(timezone.utc)
    review_after = staged_at + timedelta(days=retention_days)

    moved: list[dict[str, Any]] = []
    for item in plan["safe_delete_plan"]["items"]:
        src = Path(item["original_path"])
        dst = Path(item["staged_path"])
        if is_reparse_point(src):
            raise RuntimeError(f"Refusing to move reparse point detected before replace: {src}")
        if dst.exists():
            raise RuntimeError(f"Destination already exists in staging: {dst}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(src, dst)
        record = {
            "original_path": str(src),
            "rel_path": item["rel_path"],
            "staged_path": str(dst),
            "size_bytes": item["size_bytes"],
            "file_count": item["file_count"],
            "item_type": item["item_type"],
            "tier": item["tier"],
            "reason": item["reason"],
            "staged_at_utc": format_utc(staged_at),
            "review_after_utc": format_utc(review_after),
        }
        manifest["items"].append(record)
        moved.append(record)

    _save_manifest(staging_dir, manifest)
    return {
        "staged_count": len(moved),
        "staged_bytes": sum(m["size_bytes"] for m in moved),
        "staging_dir": str(staging_dir),
        "manifest_path": str(staging_dir / "TRASH_MANIFEST.json"),
    }


def get_status(staging_dir: Path, *, now: datetime | None = None) -> dict[str, Any]:
    staging_dir = Path(os.path.abspath(staging_dir))
    now_dt = (now or utc_now()).astimezone(timezone.utc)
    mf = staging_dir / "TRASH_MANIFEST.json"
    if not mf.exists():
        return {
            "staging_dir": str(staging_dir),
            "manifest_exists": False,
            "staged_count": 0,
            "total_bytes": 0,
            "total_gib": 0.0,
            "expired_count": 0,
            "active_count": 0,
            "reminder": "No staging manifest found yet.",
        }
    manifest = _load_manifest(staging_dir)
    items = manifest.get("items", [])
    total_bytes = sum(int(i["size_bytes"]) for i in items)
    expired = [i for i in items if now_dt >= parse_utc(i["review_after_utc"])]
    active = [i for i in items if now_dt < parse_utc(i["review_after_utc"])]
    reminder = (
        f"{len(expired)} item(s) have reached review_after_utc; inspect and run --purge-expired --confirm-purge if ready."
        if expired
        else "All staged items are still within the retention window; remember to review before purging."
    )
    return {
        "staging_dir": str(staging_dir),
        "manifest_exists": True,
        "staged_count": len(items),
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024 ** 3), 4),
        "expired_count": len(expired),
        "active_count": len(active),
        "reminder": reminder,
    }


def _cleanup_empty_staging_parents(path: Path, stop_root: Path) -> None:
    cur = path.parent
    stop_abs = os.path.abspath(stop_root)
    while os.path.abspath(cur) != stop_abs:
        try:
            cur.rmdir()
        except OSError:
            break
        cur = cur.parent


def restore_items(staging_dir: Path, item_selector: str | None = None) -> dict[str, Any]:
    staging_dir = Path(os.path.abspath(staging_dir))
    mf = staging_dir / "TRASH_MANIFEST.json"
    if not mf.exists():
        raise FileNotFoundError(f"TRASH_MANIFEST.json not found in {staging_dir}")
    manifest = _load_manifest(staging_dir)
    items = manifest.get("items", [])

    if item_selector is not None:
        sel_norm = norm_rel(item_selector).casefold()
        sel_abs = os.path.abspath(item_selector).casefold()
        selected = [
            i
            for i in items
            if norm_rel(i["rel_path"]).casefold() == sel_norm
            or os.path.abspath(i["original_path"]).casefold() == sel_abs
            or os.path.abspath(i["staged_path"]).casefold() == sel_abs
        ]
        if not selected:
            raise KeyError(f"No staged item matched --item={item_selector!r}")
    else:
        selected = list(items)

    # Validate destinations before moving anything.
    for it in selected:
        src = Path(it["staged_path"])
        dst = Path(it["original_path"])
        if not src.exists():
            raise FileNotFoundError(f"Staged payload missing: {src}")
        if dst.exists():
            raise FileExistsError(f"Restore destination already exists: {dst}")
        if not same_volume(src, dst):
            raise RuntimeError(f"Refusing cross-volume restore: {src} -> {dst}")

    restored: list[dict[str, Any]] = []
    selected_ids = {os.path.abspath(i["staged_path"]).casefold() for i in selected}
    for it in selected:
        src = Path(it["staged_path"])
        dst = Path(it["original_path"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(src, dst)
        _cleanup_empty_staging_parents(src, staging_dir)
        restored.append(it)
        manifest.setdefault("history", []).append({
            **it,
            "action": "restored",
            "action_at_utc": format_utc(utc_now()),
        })

    manifest["items"] = [
        i for i in items if os.path.abspath(i["staged_path"]).casefold() not in selected_ids
    ]
    _save_manifest(staging_dir, manifest)
    return {"restored_count": len(restored), "restored": restored}


def purge_expired(
    staging_dir: Path,
    *,
    confirm_purge: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    staging_dir = Path(os.path.abspath(staging_dir))
    now_dt = (now or utc_now()).astimezone(timezone.utc)
    mf = staging_dir / "TRASH_MANIFEST.json"
    if not mf.exists():
        return {"expired_count": 0, "purged_count": 0, "expired": [], "confirmed": confirm_purge}

    manifest = _load_manifest(staging_dir)
    items = manifest.get("items", [])
    expired = [i for i in items if now_dt >= parse_utc(i["review_after_utc"])]

    if not confirm_purge:
        return {
            "expired_count": len(expired),
            "purged_count": 0,
            "expired": expired,
            "confirmed": False,
        }

    staging_abs = os.path.abspath(staging_dir)
    purged_ids: set[str] = set()
    for it in expired:
        sp = Path(it["staged_path"])
        sp_abs = os.path.abspath(sp)
        if not sp_abs.casefold().startswith(staging_abs.casefold() + os.sep.casefold()):
            raise RuntimeError(f"Refusing to purge path outside staging_dir: {sp}")
        if is_reparse_point(sp):
            raise RuntimeError(f"Refusing to purge reparse point: {sp}")
        if sp.exists():
            if sp.is_dir():
                shutil.rmtree(sp)
            else:
                sp.unlink()
            _cleanup_empty_staging_parents(sp, staging_dir)
        purged_ids.add(sp_abs.casefold())
        manifest.setdefault("history", []).append({
            **it,
            "action": "purged",
            "action_at_utc": format_utc(now_dt),
        })

    manifest["items"] = [
        i for i in items if os.path.abspath(i["staged_path"]).casefold() not in purged_ids
    ]
    _save_manifest(staging_dir, manifest)
    return {
        "expired_count": len(expired),
        "purged_count": len(expired),
        "expired": expired,
        "confirmed": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Repository root to scan")
    parser.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING_DIR, help="Same-volume staging directory")
    parser.add_argument("--retention-days", type=int, default=DEFAULT_RETENTION_DAYS, help="Retention window in days")
    parser.add_argument("--dry-run", action="store_true", help="Read-only scan & plan (default)")
    parser.add_argument("--report-json", type=Path, default=None, help="Optional output path for JSON dry-run plan")
    parser.add_argument("--report-md", type=Path, default=None, help="Optional output path for Markdown dry-run plan")
    parser.add_argument("--apply", action="store_true", help="Stage SAFE_DELETE items (requires --confirm-stage)")
    parser.add_argument("--confirm-stage", action="store_true", help="Explicit confirmation required with --apply")
    parser.add_argument("--status", action="store_true", help="Show staged trash status from TRASH_MANIFEST.json")
    parser.add_argument("--restore", action="store_true", help="Restore staged items back to original paths")
    parser.add_argument("--item", type=str, default=None, help="Specific rel_path/original_path/staged_path for --restore")
    parser.add_argument("--purge-expired", action="store_true", help="List expired staged items (delete only with --confirm-purge)")
    parser.add_argument("--confirm-purge", action="store_true", help="Explicit confirmation to delete expired items")
    parser.add_argument("--now-utc", type=str, default=None, help="Override UTC timestamp (ISO-8601) for testing/status")
    args = parser.parse_args(argv)

    now_dt = parse_utc(args.now_utc) if args.now_utc else None
    action_flags = sum(bool(x) for x in (args.apply, args.status, args.restore, args.purge_expired))
    if action_flags > 1:
        print("Error: specify at most one of --apply, --status, --restore, --purge-expired.", file=sys.stderr)
        return 2

    if args.status:
        st = get_status(args.staging_dir, now=now_dt)
        print(
            f"status: staged={st['staged_count']} total_bytes={st['total_bytes']} "
            f"({st['total_gib']:.4f} GiB) expired={st['expired_count']} active={st['active_count']}\n"
            f"reminder: {st['reminder']}"
        )
        return 0

    if args.restore:
        res = restore_items(args.staging_dir, item_selector=args.item)
        print(f"restored {res['restored_count']} item(s) from {args.staging_dir}")
        return 0

    if args.purge_expired:
        res = purge_expired(args.staging_dir, confirm_purge=args.confirm_purge, now=now_dt)
        print(f"expired={res['expired_count']} purged={res['purged_count']} confirmed={res['confirmed']}")
        for it in res["expired"]:
            print(f"  - {it['rel_path']} ({it['size_bytes']} B, review_after={it['review_after_utc']})")
        if res["expired_count"] > 0 and not args.confirm_purge:
            print("Dry listing only: pass --confirm-purge to permanently delete expired items.")
        return 0

    if args.apply:
        if not args.confirm_stage:
            print("Refusing --apply without --confirm-stage. Zero files moved.", file=sys.stderr)
            return 2
        res = apply_staging(args.root, args.staging_dir, retention_days=args.retention_days, now=now_dt)
        print(
            f"staged {res['staged_count']} item(s) ({res['staged_bytes']} B) -> {res['staging_dir']}"
        )
        return 0

    # Default: strictly read-only --dry-run
    plan = build_plan(args.root, args.staging_dir)
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.report_md:
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        args.report_md.write_text(_render_plan_markdown(plan), encoding="utf-8")
    if not args.report_json and not args.report_md:
        print(_render_plan_markdown(plan), end="")
    else:
        sd = plan["safe_delete_plan"]
        print(
            f"dry-run: items={sd['item_count']} bytes={sd['total_bytes']} ({sd['total_gib']:.4f} GiB) "
            f"conflicts={len(plan['conflicts'])} skipped_reparse={len(plan['skipped_reparse_points'])}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
