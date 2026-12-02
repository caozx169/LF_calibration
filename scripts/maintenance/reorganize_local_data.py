"""Safe five-tier local data audit and same-volume trash-staging tool.

Defaults strictly to read-only ``--dry-run`` planning. Never modifies ``--root``
unless both ``--apply`` and ``--confirm-stage`` are explicitly supplied, and only
stages verified ``SAFE_DELETE`` targets via same-volume ``os.replace``.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from typing import Any, Iterable, Iterator

DEFAULT_ROOT = Path(r"d:\BBNC\LF_calibration_v2")
DEFAULT_STAGING_DIR = Path(r"D:\BBNC\_trash_staging\20261202")
DEFAULT_RETENTION_DAYS = 14
WINDOWS_PATH_LIMIT = 240
FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
LOCK_FILENAME = ".reorganize.lock"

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
    "tmp/lfdisp_causes",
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
# Each entry maps tar_rel -> (expected_unpacked_dir_rel, reason).
# build_plan() verifies unpacked member paths and sizes; apply_staging() additionally verifies SHA-256.
SAFE_DELETE_TAR_CARVE_OUTS: dict[str, tuple[str, str]] = {
    "runs/20261201_dual_analysis/cache/chunk1_white_atlas_lidar_meta.tar": (
        "runs/20261201_dual_analysis/cache/chunk1",
        "Redundant .tar archive in active dual_analysis cache (verified parity with unpacked chunk1/)",
    ),
    "runs/20261201_dual_analysis/cache/chunk2_raw_rois_13x13.tar": (
        "runs/20261201_dual_analysis/cache/chunk2_13x13",
        "Redundant .tar archive in active dual_analysis cache (verified parity with unpacked chunk2_13x13/)",
    ),
    "runs/20261201_dual_analysis/cache/chunk2_raw_rois_9x9.tar": (
        "runs/20261201_dual_analysis/cache/chunk2_9x9",
        "Redundant .tar archive in active dual_analysis cache (verified parity with unpacked chunk2_9x9/)",
    ),
}

# Narrowed binary cache policy for tmp/lfdisp_causes/ (source .py, docs .md/.txt, JSON/JSONL, plots stay in COLD_ARCHIVE).
SAFE_DELETE_CACHE_EXTENSIONS: frozenset[str] = frozenset({
    ".npz", ".npy", ".bin", ".tif", ".tiff", ".pyc", ".pyo", ".pt", ".pth", ".ckpt",
})

SAFE_DELETE_CAUSES_CACHE_DIRS: dict[str, str] = {
    "tmp/lfdisp_causes/zproj_maskvalid": "Disposable mask-validity _z_proj.tif cache (20251222 diagnostic rerun)",
    "tmp/lfdisp_causes/gt_inconsistent_masks": "Disposable binary .npz mask dump cache (gt_inconsistent_masks)",
    "tmp/lfdisp_causes/objects/seeds": "Disposable binary .npz geometry seed cache (objects/seeds)",
    "tmp/lfdisp_causes/objects/masks": "Disposable binary .npz mask dump cache (objects/masks)",
    "tmp/lfdisp_causes/objects/final/masks": "Disposable binary .npz mask dump cache (objects/final/masks)",
    "tmp/lfdisp_causes/objects/final_v2/masks": "Disposable binary .npz mask dump cache (objects/final_v2/masks)",
    "tmp/lfdisp_causes/objects/claim_review_tmp/__pycache__": "Python __pycache__ bytecode cache",
    "tmp/lfdisp_causes/cache": "Disposable binary cache subdirectory under tmp/lfdisp_causes",
}

SAFE_DELETE_EXACT_CACHE_FILES: dict[str, str] = {
    "tmp/lfdisp_causes/objects/v4_pred_1222.npz": "Disposable 156 MB binary .npz prediction dump (objects/v4_pred_1222.npz)",
}

# SAFE_DELETE directories (protected children/tracked files always override).
SAFE_DELETE_DIRS: dict[str, tuple[str, bool]] = {
    # rel_path -> (reason, require_empty)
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


def _validate_rel_path(rel_path: str) -> Path:
    if not isinstance(rel_path, str) or not rel_path or "\x00" in rel_path:
        raise RuntimeError(f"Invalid relative path in manifest/plan: {rel_path!r}")
    if rel_path.startswith(("/", "\\")) or "\\" in rel_path:
        raise RuntimeError(f"Non-normalized or rooted relative path rejected: {rel_path!r}")
    if os.path.splitdrive(rel_path)[0] or ":" in rel_path.split("/")[0]:
        raise RuntimeError(f"Drive-prefixed relative path rejected: {rel_path!r}")
    parts = rel_path.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise RuntimeError(f"Traversal or empty segment in relative path rejected: {rel_path!r}")
    return Path(*parts)


def _assert_safe_dir_base(base_dir: Path, label: str = "directory") -> Path:
    base_abs = Path(os.path.abspath(base_dir))
    check_chain = [base_abs, *base_abs.parents] if os.name == "nt" else [base_abs]
    for p in check_chain:
        if os.path.lexists(p) and is_reparse_point(p):
            raise RuntimeError(f"Refusing {label} with reparse-point/symlink path or ancestor: {p}")
    return base_abs


def _assert_no_reparse_ancestors_and_within(
    base_dir: Path,
    target_path: Path,
    *,
    allow_equal: bool = False,
) -> Path:
    base_abs = _assert_safe_dir_base(base_dir, "base_dir")
    target_abs = Path(os.path.abspath(target_path))
    try:
        rel = target_abs.relative_to(base_abs)
    except ValueError as exc:
        raise RuntimeError(f"Path {target_abs} escapes approved base {base_abs}") from exc

    cur = base_abs
    if os.path.lexists(cur) and is_reparse_point(cur):
        raise RuntimeError(f"Refusing reparse-point base directory: {cur}")
    for part in rel.parts:
        cur = cur / part
        if os.path.lexists(cur) and is_reparse_point(cur):
            raise RuntimeError(f"Refusing path with reparse-point/symlink ancestor or leaf: {cur}")

    base_resolved = base_abs.resolve(strict=False)
    target_resolved = target_abs.resolve(strict=False)
    try:
        target_resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise RuntimeError(
            f"Resolved path {target_resolved} escapes approved base {base_resolved}"
        ) from exc
    if not allow_equal and target_resolved == base_resolved:
        raise RuntimeError(f"Target path {target_resolved} must be strictly inside {base_resolved}")
    return target_abs


def _assert_no_nested_reparse(path: Path) -> None:
    if is_reparse_point(path):
        raise RuntimeError(f"Refusing reparse point: {path}")
    if not os.path.lexists(path) or not path.is_dir():
        return
    stack = [path]
    while stack:
        cur = stack.pop()
        if is_reparse_point(cur):
            raise RuntimeError(f"Refusing nested reparse point: {cur}")
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    ep = Path(entry.path)
                    if is_reparse_point(ep):
                        raise RuntimeError(f"Refusing nested reparse point: {ep}")
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(ep)
        except OSError as exc:
            raise RuntimeError(f"Failed scanning {cur} for nested reparse points: {exc}") from exc


@contextmanager
def _staging_lock(staging_dir: Path) -> Iterator[Path]:
    staging_abs = _assert_safe_dir_base(staging_dir, "staging_dir")
    lock_path = staging_abs / LOCK_FILENAME
    if os.path.lexists(lock_path) and is_reparse_point(lock_path):
        raise RuntimeError(f"Refusing reparse point lock file: {lock_path}")
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
    locked = False
    try:
        try:
            if os.name == "nt":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except OSError as exc:
            holder = ""
            try:
                holder = lock_path.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                pass
            raise RuntimeError(
                f"Staging lock already held at {lock_path}" + (f" ({holder})" if holder else "")
            ) from exc

        payload = json.dumps({"pid": os.getpid(), "acquired_at_utc": format_utc(utc_now())}) + "\n"
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, payload.encode("utf-8"))
        yield lock_path
    finally:
        if locked:
            try:
                if os.name == "nt":
                    import msvcrt

                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        try:
            os.close(fd)
        except OSError:
            pass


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
    git_marker = root / ".git"
    if not os.path.lexists(git_marker):
        return set()
    try:
        res = subprocess.run(
            ["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root), "ls-files", "-z"],
            capture_output=True,
            check=False,
        )
    except OSError as exc:
        raise RuntimeError(f"Failed to execute git ls-files for {root}: {exc}") from exc
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git ls-files failed closed for {root} (rc={res.returncode}): {err}")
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


def _has_reparse_ancestor_under(base_dir: Path, target_path: Path) -> str | None:
    """Return the first reparse-point rel_path along base_dir -> target_path, or None."""
    base_abs = Path(os.path.abspath(base_dir))
    target_abs = Path(os.path.abspath(target_path))
    try:
        rel = target_abs.relative_to(base_abs)
    except ValueError:
        return norm_rel(str(target_abs))
    cur = base_abs
    if os.path.lexists(cur) and is_reparse_point(cur):
        return "."
    for part in rel.parts:
        cur = cur / part
        if os.path.lexists(cur) and is_reparse_point(cur):
            return cur.relative_to(base_abs).as_posix()
    return None


def _verify_tar_unpacked_parity(
    root: Path,
    tar_rel: str,
    unpacked_dir_rel: str,
    *,
    verify_sha256: bool = False,
) -> tuple[bool, str, dict[str, Any]]:
    """Verify unpacked sibling dir exists and matches every tar member (path, size, optional SHA-256)."""
    tar_abs = root / _validate_rel_path(tar_rel)
    unpacked_abs = root / _validate_rel_path(unpacked_dir_rel)
    expected_prefix = Path(unpacked_dir_rel).name

    try:
        _assert_no_reparse_ancestors_and_within(root, tar_abs)
    except RuntimeError as exc:
        return False, str(exc), {"tar_rel": tar_rel, "unpacked_dir": unpacked_dir_rel}

    if not os.path.lexists(unpacked_abs) or not unpacked_abs.is_dir():
        return (
            False,
            f"missing unpacked directory {unpacked_dir_rel}",
            {"tar_rel": tar_rel, "unpacked_dir": unpacked_dir_rel},
        )
    try:
        _assert_no_reparse_ancestors_and_within(root, unpacked_abs)
    except RuntimeError as exc:
        return False, str(exc), {"tar_rel": tar_rel, "unpacked_dir": unpacked_dir_rel}

    member_count = 0
    try:
        with tarfile.open(tar_abs, "r") as tf:
            for member in tf.getmembers():
                if not member.isfile() and not member.isdir():
                    return (
                        False,
                        f"tar contains unsupported non-regular member {member.name!r}",
                        {"tar_rel": tar_rel, "unpacked_dir": unpacked_dir_rel},
                    )
                raw_name = member.name.replace("\\", "/")
                while raw_name.startswith("./"):
                    raw_name = raw_name[2:]
                raw_name = raw_name.strip("/")
                if not raw_name:
                    continue
                try:
                    rel_member = _validate_rel_path(raw_name)
                except RuntimeError as exc:
                    return (
                        False,
                        f"unsafe tar member path {member.name!r}: {exc}",
                        {"tar_rel": tar_rel, "unpacked_dir": unpacked_dir_rel},
                    )
                if rel_member.parts[0] != expected_prefix:
                    return (
                        False,
                        f"tar member {raw_name!r} outside expected unpacked prefix {expected_prefix!r}",
                        {"tar_rel": tar_rel, "unpacked_dir": unpacked_dir_rel},
                    )
                if member.isdir():
                    continue
                member_count += 1
                sub_rel = Path(*rel_member.parts[1:]) if len(rel_member.parts) > 1 else None
                if sub_rel is None:
                    return (
                        False,
                        f"tar file member {raw_name!r} missing relative path under {expected_prefix}/",
                        {"tar_rel": tar_rel, "unpacked_dir": unpacked_dir_rel},
                    )
                disk_path = unpacked_abs / sub_rel
                try:
                    _assert_no_reparse_ancestors_and_within(unpacked_abs, disk_path)
                except RuntimeError as exc:
                    return (
                        False,
                        f"unpacked member reparse/boundary check failed for {raw_name}: {exc}",
                        {"tar_rel": tar_rel, "unpacked_dir": unpacked_dir_rel},
                    )
                if not os.path.lexists(disk_path) or not disk_path.is_file():
                    return (
                        False,
                        f"missing unpacked member {raw_name}",
                        {"tar_rel": tar_rel, "unpacked_dir": unpacked_dir_rel, "missing_member": raw_name},
                    )
                disk_size = os.lstat(disk_path).st_size
                if disk_size != member.size:
                    return (
                        False,
                        f"size mismatch for {raw_name} (tar={member.size} B, disk={disk_size} B)",
                        {"tar_rel": tar_rel, "unpacked_dir": unpacked_dir_rel, "mismatched_member": raw_name},
                    )
                if verify_sha256:
                    src_f = tf.extractfile(member)
                    if src_f is None:
                        return (
                            False,
                            f"unable to extract tar member {raw_name} for SHA-256 verification",
                            {"tar_rel": tar_rel, "unpacked_dir": unpacked_dir_rel},
                        )
                    h_tar = hashlib.sha256()
                    with src_f:
                        while True:
                            chunk = src_f.read(1024 * 1024)
                            if not chunk:
                                break
                            h_tar.update(chunk)
                    h_disk = hashlib.sha256()
                    with open(disk_path, "rb") as df:
                        while True:
                            chunk = df.read(1024 * 1024)
                            if not chunk:
                                break
                            h_disk.update(chunk)
                    if h_tar.digest() != h_disk.digest():
                        return (
                            False,
                            f"SHA-256 mismatch for {raw_name}",
                            {"tar_rel": tar_rel, "unpacked_dir": unpacked_dir_rel, "mismatched_member": raw_name},
                        )
    except (tarfile.TarError, OSError, EOFError) as exc:
        return (
            False,
            f"unreadable or corrupt tar archive: {exc}",
            {"tar_rel": tar_rel, "unpacked_dir": unpacked_dir_rel},
        )

    if member_count == 0:
        return (
            False,
            "tar archive contains 0 regular file members",
            {"tar_rel": tar_rel, "unpacked_dir": unpacked_dir_rel},
        )

    mode_label = "SHA-256+size" if verify_sha256 else "size"
    return (
        True,
        f"{mode_label} parity {member_count}/{member_count} verified",
        {"tar_rel": tar_rel, "unpacked_dir": unpacked_dir_rel, "member_count": member_count, "mode": mode_label},
    )


def build_plan(
    root: Path,
    staging_dir: Path = DEFAULT_STAGING_DIR,
    *,
    extra_protected: Iterable[str] | None = None,
    verify_tar_sha256: bool = False,
) -> dict[str, Any]:
    """Scan ``root`` read-only and build a safe 5-tier cleanup plan."""
    root = _assert_safe_dir_base(root, "root")
    staging_dir = _assert_safe_dir_base(staging_dir, "staging_dir")
    staging_payload = staging_dir / "payload"
    scan_started = utc_now()

    tracked_files = load_git_tracked_files(root)
    extra_set = {norm_rel(p) for p in (extra_protected or ())}
    protected_exact_files = set(EXACT_PROTECTED_FILES) | set(V2_PROTECTED_RUNS_FILES) | tracked_files | extra_set
    protected_trees = set(ER16_PROTECTED_TREES) | set(CROSS_REPO_LFDISP_NL_DIRS)
    protected_ancestors = _ancestors(protected_exact_files) | _ancestors(protected_trees)

    skipped_reparse: list[str] = []
    protected_preserved: list[dict[str, str]] = []
    tar_verifications: list[dict[str, Any]] = []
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
        if not os.path.lexists(top_path):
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

    def _record_protected(rel: str, reason: str, *, tier: str | None = None) -> None:
        entry: dict[str, str] = {"rel_path": rel, "reason": reason}
        if tier is not None:
            entry["tier"] = tier
        protected_preserved.append(entry)

    def _plan_safe_dir_recursive(
        rel_dir: str,
        reason: str,
        require_empty: bool,
        *,
        allowed_extensions: frozenset[str] | None = None,
    ) -> None:
        dir_abs = root / _validate_rel_path(rel_dir)
        rp_anc = _has_reparse_ancestor_under(root, dir_abs)
        if rp_anc is not None:
            if rp_anc not in skipped_reparse:
                skipped_reparse.append(rp_anc)
            return
        if not os.path.lexists(dir_abs):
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
            if (
                fp in protected_exact_files
                or _matches_tree(fp, protected_trees) is not None
                or (allowed_extensions is not None and Path(fp).suffix.lower() not in allowed_extensions)
            )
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
            elif allowed_extensions is not None and Path(fp).suffix.lower() not in allowed_extensions:
                _record_protected(fp, "non-cache source/doc/artifact preserved", tier="COLD_ARCHIVE")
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
                    if allowed_extensions is not None and ep.suffix.lower() not in allowed_extensions:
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

    # 2b. Narrowed binary cache handling inside COLD_ARCHIVE tmp/lfdisp_causes/.
    causes_root = root / "tmp/lfdisp_causes"
    if os.path.lexists(causes_root) and not is_reparse_point(causes_root) and causes_root.is_dir():
        _record_protected(
            "tmp/lfdisp_causes",
            "COLD_ARCHIVE: non-cache .py source, summaries, docs, JSON/JSONL, and plots preserved",
            tier="COLD_ARCHIVE",
        )
        carve_out_abs = root / "tmp/lfdisp_causes/summary_pred_old_new.txt"
        if os.path.lexists(carve_out_abs):
            _record_protected(
                "tmp/lfdisp_causes/summary_pred_old_new.txt",
                "exact file carve-out (docs/pipeline/asset_contracts.md:77)",
                tier="KEEP_IN_PLACE",
            )

    for rel_dir, reason in SAFE_DELETE_CAUSES_CACHE_DIRS.items():
        if _matches_tree(rel_dir, protected_trees) is not None:
            _record_protected(rel_dir, "protected tree overrides SAFE_DELETE")
            continue
        _plan_safe_dir_recursive(
            rel_dir,
            reason,
            False,
            allowed_extensions=SAFE_DELETE_CACHE_EXTENSIONS,
        )

    for rel_file, reason in SAFE_DELETE_EXACT_CACHE_FILES.items():
        file_abs = root / _validate_rel_path(rel_file)
        rp_anc = _has_reparse_ancestor_under(root, file_abs)
        if rp_anc is not None:
            if rp_anc not in skipped_reparse:
                skipped_reparse.append(rp_anc)
            continue
        if not os.path.lexists(file_abs):
            continue
        if is_reparse_point(file_abs):
            skipped_reparse.append(rel_file)
            continue
        if rel_file in protected_exact_files or _matches_tree(rel_file, protected_trees) is not None:
            _record_protected(rel_file, "protected path overrides cache carve-out")
            continue
        if file_abs.suffix.lower() not in SAFE_DELETE_CACHE_EXTENSIONS:
            _record_protected(rel_file, "non-cache extension rejected from SAFE_DELETE", tier="COLD_ARCHIVE")
            continue
        if file_abs.is_file():
            st = os.lstat(file_abs)
            planned_stage_items.append({
                "rel_path": rel_file,
                "original_path": str(file_abs),
                "staged_path": str(staging_payload / rel_file),
                "item_type": "file",
                "size_bytes": st.st_size,
                "file_count": 1,
                "tier": "SAFE_DELETE",
                "reason": reason,
            })
            file_snapshots_for_recheck.append((rel_file, file_abs, st.st_size, st.st_mtime_ns))

    # 3. Evaluate the 3 exact .tar carve-outs inside active runs/20261201_dual_analysis/cache/
    #    ONLY after verifying unpacked sibling directory + member path/size (and SHA-256 on --apply).
    for tar_rel, (unpacked_dir_rel, reason) in SAFE_DELETE_TAR_CARVE_OUTS.items():
        tar_abs = root / _validate_rel_path(tar_rel)
        rp_anc = _has_reparse_ancestor_under(root, tar_abs)
        if rp_anc is not None:
            if rp_anc not in skipped_reparse:
                skipped_reparse.append(rp_anc)
            continue
        if not os.path.lexists(tar_abs):
            continue
        if is_reparse_point(tar_abs):
            skipped_reparse.append(tar_rel)
            continue
        if tar_rel in protected_exact_files or _matches_tree(tar_rel, protected_trees) is not None:
            _record_protected(tar_rel, "protected path overrides .tar carve-out")
            continue
        if tar_abs.is_file():
            verified_ok, detail, vinfo = _verify_tar_unpacked_parity(
                root,
                tar_rel,
                unpacked_dir_rel,
                verify_sha256=verify_tar_sha256,
            )
            if not verified_ok:
                downgrade_reason = f"Downgraded to KEEP_IN_PLACE (unverified .tar redundancy): {detail}"
                _record_protected(tar_rel, downgrade_reason, tier="KEEP_IN_PLACE")
                tar_verifications.append({
                    **vinfo,
                    "status": "KEEP_IN_PLACE",
                    "reason": downgrade_reason,
                })
                continue
            tar_verifications.append({
                **vinfo,
                "status": "SAFE_DELETE",
                "reason": detail,
            })
            st = os.lstat(tar_abs)
            planned_stage_items.append({
                "rel_path": tar_rel,
                "original_path": str(tar_abs),
                "staged_path": str(staging_payload / tar_rel),
                "item_type": "file",
                "size_bytes": st.st_size,
                "file_count": 1,
                "tier": "SAFE_DELETE",
                "reason": f"{reason} [{detail}]",
            })
            file_snapshots_for_recheck.append((tar_rel, tar_abs, st.st_size, st.st_mtime_ns))

    # 4. Safety checks: case-folded collisions, path length >= 240, mid-scan changes, ancestor bounds.
    seen_dst_casefold: dict[str, str] = {}
    existing_staged_casefold: set[str] = set()
    manifest_file = staging_dir / "TRASH_MANIFEST.json"
    if manifest_file.exists():
        try:
            existing_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            for prev in existing_manifest.get("items", []):
                prev_status = prev.get("status", "staged")
                if prev_status in ("restored", "purged"):
                    continue
                prev_rel = prev.get("rel_path")
                if isinstance(prev_rel, str) and prev_rel:
                    try:
                        cand_dst = staging_payload / _validate_rel_path(prev_rel)
                    except RuntimeError:
                        continue
                    if prev_status == "staging_pending" and not os.path.lexists(cand_dst):
                        continue
                    existing_staged_casefold.add(os.path.abspath(cand_dst).casefold())
        except (OSError, ValueError):
            pass

    for item in planned_stage_items:
        rel_sub = _validate_rel_path(item["rel_path"])
        src_abs = root / rel_sub
        dst_abs = staging_payload / rel_sub
        for base_dir, label, cand in ((root, "source", src_abs), (staging_payload, "destination", dst_abs)):
            try:
                _assert_no_reparse_ancestors_and_within(base_dir, cand)
            except RuntimeError as exc:
                conflicts.append({
                    "type": "unsafe_path_or_reparse_ancestor",
                    "side": label,
                    "rel_path": item["rel_path"],
                    "detail": str(exc),
                })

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
        if dst_cf in existing_staged_casefold or os.path.lexists(dst_abs):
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
        "tar_verifications": tar_verifications,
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
    if plan.get("tar_verifications"):
        lines += [
            "",
            "## `.tar` Redundancy Verification",
            "",
            "| Archive | Unpacked Sibling | Status | Detail |",
            "|---|---|---|---|",
        ]
        for tv in plan["tar_verifications"]:
            lines.append(
                f"| `{tv['tar_rel']}` | `{tv['unpacked_dir']}` | {tv['status']} | {tv['reason']} |"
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


def _write_text_atomic(path: Path, text: str) -> None:
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _write_staging_readme(staging_dir: Path, manifest: dict[str, Any]) -> None:
    items = [i for i in manifest.get("items", []) if i.get("status", "staged") in ("staged", "restoring")]
    anomalous = [
        i
        for i in manifest.get("items", [])
        if i.get("status", "staged") not in ("staged", "restoring", "restored", "purged")
    ]
    total_bytes = sum(int(i["size_bytes"]) for i in items)
    root_str = manifest.get("root", str(DEFAULT_ROOT))
    readme_lines = [
        "# LF_calibration_v2 Same-Volume Trash Staging",
        "",
        f"- **Repository Root**: `{root_str}`",
        f"- **Staging Directory**: `{staging_dir}`",
        f"- **Created UTC**: `{manifest.get('created_at_utc', '')}`",
        f"- **Updated UTC**: `{manifest.get('updated_at_utc', '')}`",
        f"- **Staged Items**: `{len(items)}`",
        f"- **Total Bytes**: `{total_bytes:,}` B (`{format_gib(total_bytes)}`)",
        "",
        "## Commands",
        "",
        f"- Check status: `python scripts/maintenance/reorganize_local_data.py --staging-dir \"{staging_dir}\" --status`",
        f"- Restore all: `python scripts/maintenance/reorganize_local_data.py --root \"{root_str}\" --staging-dir \"{staging_dir}\" --restore`",
        f"- Restore one: `python scripts/maintenance/reorganize_local_data.py --root \"{root_str}\" --staging-dir \"{staging_dir}\" --restore --item <rel_or_orig>`",
        f"- Purge expired (dry list): `python scripts/maintenance/reorganize_local_data.py --staging-dir \"{staging_dir}\" --purge-expired`",
        f"- Purge expired (delete): `python scripts/maintenance/reorganize_local_data.py --staging-dir \"{staging_dir}\" --purge-expired --confirm-purge`",
        "",
        "## Currently Staged Items",
        "",
        "| Relative Path | Status | Size (B) | Staged At (UTC) | Review After (UTC) | Reason |",
        "|---|---|---:|---|---|---|",
    ]
    for it in items:
        readme_lines.append(
            f"| `{it['rel_path']}` | {it.get('status', 'staged')} | {it['size_bytes']:,} | {it['staged_at_utc']} | {it['review_after_utc']} | {it['reason']} |"
        )
    if anomalous:
        readme_lines += [
            "",
            "## Incomplete / Anomalous Items",
            "",
            "| Relative Path | Status | Original Size (B) | Staged At (UTC) | Review After (UTC) | Reason |",
            "|---|---|---:|---|---|---|",
        ]
        for it in anomalous:
            readme_lines.append(
                f"| `{it.get('rel_path', '')}` | {it.get('status', 'unknown')} | {int(it.get('size_bytes', 0)):,} | {it.get('staged_at_utc', '')} | {it.get('review_after_utc', '')} | {it.get('reason', '')} |"
            )
    _write_text_atomic(staging_dir / "README.md", "\n".join(readme_lines) + "\n")


def _new_manifest(root: Path, staging_dir: Path) -> dict[str, Any]:
    now_str = format_utc(utc_now())
    return {
        "schema_version": "1.0",
        "root": str(root),
        "staging_dir": str(staging_dir),
        "created_at_utc": now_str,
        "updated_at_utc": now_str,
        "items": [],
        "history": [],
    }


def _load_manifest(staging_dir: Path, *, root: Path | None = None) -> dict[str, Any]:
    mf = staging_dir / "TRASH_MANIFEST.json"
    if not mf.exists():
        if root is None:
            raise FileNotFoundError(f"TRASH_MANIFEST.json not found in {staging_dir}")
        return _new_manifest(root, staging_dir)
    try:
        data = json.loads(mf.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Failed to read TRASH_MANIFEST.json at {mf}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("items", []), list):
        raise RuntimeError(f"Invalid TRASH_MANIFEST.json structure at {mf}")
    return data


def _save_manifest(staging_dir: Path, manifest: dict[str, Any]) -> None:
    _assert_safe_dir_base(staging_dir, "staging_dir")
    staging_dir.mkdir(parents=True, exist_ok=True)
    manifest["updated_at_utc"] = format_utc(utc_now())
    _write_text_atomic(
        staging_dir / "TRASH_MANIFEST.json",
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
    )
    _write_staging_readme(staging_dir, manifest)


def _validate_manifest_context(
    manifest: dict[str, Any],
    staging_dir: Path,
    *,
    root: Path | None = None,
) -> Path:
    staging_abs = _assert_safe_dir_base(staging_dir, "staging_dir")
    manifest_staging = manifest.get("staging_dir")
    if not manifest_staging or os.path.normcase(os.path.abspath(manifest_staging)) != os.path.normcase(str(staging_abs)):
        raise RuntimeError(
            f"Refusing relocated or mismatched manifest: expected staging_dir={staging_abs}, got {manifest_staging!r}"
        )
    manifest_root = manifest.get("root")
    if root is not None:
        approved_root = _assert_safe_dir_base(root, "root")
        if manifest_root is not None and os.path.normcase(os.path.abspath(manifest_root)) != os.path.normcase(str(approved_root)):
            raise RuntimeError(
                f"Refusing manifest root mismatch: expected root={approved_root}, got {manifest_root!r}"
            )
        return approved_root
    if not manifest_root:
        raise RuntimeError("TRASH_MANIFEST.json missing 'root' and no --root provided")
    return _assert_safe_dir_base(Path(manifest_root), "root")


def _reconstruct_item_paths(
    item: dict[str, Any],
    approved_root: Path | None,
    staging_payload: Path,
    *,
    require_orig: bool = True,
) -> tuple[Path | None, Path]:
    rel_sub = _validate_rel_path(str(item.get("rel_path", "")))
    staged_path = staging_payload / rel_sub
    _assert_no_reparse_ancestors_and_within(staging_payload, staged_path)
    if "staged_path" in item and os.path.normcase(os.path.abspath(item["staged_path"])) != os.path.normcase(os.path.abspath(staged_path)):
        raise RuntimeError(
            f"Tampered or relocated staged_path in manifest for {item.get('rel_path')!r}: "
            f"{item.get('staged_path')!r} != {staged_path}"
        )
    orig_path: Path | None = None
    if approved_root is not None:
        orig_path = approved_root / rel_sub
        _assert_no_reparse_ancestors_and_within(approved_root, orig_path)
        if "original_path" in item and os.path.normcase(os.path.abspath(item["original_path"])) != os.path.normcase(os.path.abspath(orig_path)):
            raise RuntimeError(
                f"Tampered original_path in manifest for {item.get('rel_path')!r}: "
                f"{item.get('original_path')!r} != {orig_path}"
            )
    elif require_orig:
        raise RuntimeError("Approved root is required to reconstruct original_path")
    return orig_path, staged_path


def _append_history_once(manifest: dict[str, Any], record: dict[str, Any]) -> None:
    history = manifest.setdefault("history", [])
    key = (
        norm_rel(str(record.get("rel_path", ""))),
        str(record.get("staged_at_utc", "")),
        str(record.get("status", "")),
    )
    for existing in history:
        ex_key = (
            norm_rel(str(existing.get("rel_path", ""))),
            str(existing.get("staged_at_utc", "")),
            str(existing.get("status", "")),
        )
        if ex_key == key:
            return
    history.append(record)


def _reconcile_manifest(
    manifest: dict[str, Any],
    staging_dir: Path,
    approved_root: Path,
    *,
    mutate: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Reconcile any crash-interrupted 'staging_pending', 'restoring', or 'purging' entries against disk state."""
    staging_payload = staging_dir / "payload"
    active_staged: list[dict[str, Any]] = []
    remaining_items: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    changed = False

    for entry in manifest.get("items", []):
        orig_path, staged_path = _reconstruct_item_paths(entry, approved_root, staging_payload)
        assert orig_path is not None
        status = entry.get("status", "staged")

        if status == "staged":
            if os.path.lexists(staged_path):
                active_staged.append(entry)
                remaining_items.append(entry)
            else:
                anomalies.append({
                    "rel_path": entry["rel_path"],
                    "status": status,
                    "issue": "staged_payload_missing",
                })
                remaining_items.append(entry)
        elif status == "staging_pending":
            src_exists = os.path.lexists(orig_path)
            dst_exists = os.path.lexists(staged_path)
            if not src_exists and dst_exists:
                promoted = dict(entry)
                promoted["status"] = "staged"
                active_staged.append(promoted)
                remaining_items.append(promoted)
                changed = True
            elif src_exists and not dst_exists:
                changed = True
                if mutate:
                    manifest.setdefault("history", []).append({
                        **entry,
                        "status": "staging_aborted_unmoved",
                        "action": "staging_aborted_unmoved",
                        "action_at_utc": format_utc(utc_now()),
                    })
            else:
                anomalies.append({
                    "rel_path": entry["rel_path"],
                    "status": status,
                    "issue": "conflict_both_exist" if (src_exists and dst_exists) else "missing_both",
                })
                remaining_items.append(entry)
        elif status == "restoring":
            src_exists = os.path.lexists(orig_path)
            dst_exists = os.path.lexists(staged_path)
            if src_exists and not dst_exists:
                changed = True
                if mutate:
                    manifest.setdefault("history", []).append({
                        **entry,
                        "status": "restored",
                        "action": "restored",
                        "action_at_utc": format_utc(utc_now()),
                    })
            elif not src_exists and dst_exists:
                reverted = dict(entry)
                reverted["status"] = "staged"
                active_staged.append(reverted)
                remaining_items.append(reverted)
                changed = True
            else:
                anomalies.append({
                    "rel_path": entry["rel_path"],
                    "status": status,
                    "issue": "conflict_both_exist" if (src_exists and dst_exists) else "missing_both",
                })
                remaining_items.append(entry)
        elif status == "purging":
            if not os.path.lexists(staged_path):
                changed = True
                if mutate:
                    _append_history_once(
                        manifest,
                        {
                            **entry,
                            "status": "purged",
                            "action": "purged",
                            "action_at_utc": entry.get("action_at_utc", format_utc(utc_now())),
                        },
                    )
            else:
                # Deletion had already started before interruption/failure; payload may be
                # partially deleted on disk, so never revert 'purging' back to 'staged'.
                anomalies.append({
                    "rel_path": entry["rel_path"],
                    "status": status,
                    "issue": "purge_incomplete",
                    "detail": (
                        "Purge started but staged payload still exists on disk (deletion incomplete; "
                        "not restorable; re-run --purge-expired --confirm-purge to finish cleanup)."
                    ),
                })
                remaining_items.append(entry)
        elif status in ("restored", "purged"):
            changed = True
            if mutate:
                _append_history_once(
                    manifest,
                    {
                        **entry,
                        "action": status,
                        "action_at_utc": entry.get("action_at_utc", format_utc(utc_now())),
                    },
                )
        else:
            anomalies.append({
                "rel_path": entry.get("rel_path"),
                "status": status,
                "issue": "unknown_status",
            })
            remaining_items.append(entry)

    if mutate:
        manifest["items"] = remaining_items
    return active_staged, anomalies, changed


def apply_staging(
    root: Path,
    staging_dir: Path,
    retention_days: int = DEFAULT_RETENTION_DAYS,
    *,
    now: datetime | None = None,
    extra_protected: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Move planned SAFE_DELETE targets to ``staging_dir`` via same-volume ``os.replace``."""
    root = _assert_safe_dir_base(root, "root")
    staging_dir = _assert_safe_dir_base(staging_dir, "staging_dir")
    staging_payload = staging_dir / "payload"
    if not same_volume(root, staging_dir):
        raise RuntimeError(
            f"Refusing cross-volume move: root={root} and staging_dir={staging_dir} are on different volumes."
        )

    created_staging = not os.path.lexists(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    try:
        with _staging_lock(staging_dir):
            manifest = _load_manifest(staging_dir, root=root)
            approved_root = _validate_manifest_context(manifest, staging_dir, root=root)
            if manifest.get("items"):
                _, anomalies, changed = _reconcile_manifest(manifest, staging_dir, approved_root, mutate=True)
                if changed:
                    _save_manifest(staging_dir, manifest)
                if anomalies:
                    raise RuntimeError(f"Unresolved staging manifest anomalies detected: {anomalies[0]}")

            plan = build_plan(
                approved_root,
                staging_dir,
                extra_protected=extra_protected,
                verify_tar_sha256=True,
            )
            if plan["conflicts"]:
                raise RuntimeError(f"Refusing to stage due to {len(plan['conflicts'])} conflict(s): {plan['conflicts'][0]}")

            staged_at = (now or utc_now()).astimezone(timezone.utc)
            review_after = staged_at + timedelta(days=retention_days)

            moved: list[dict[str, Any]] = []
            for item in plan["safe_delete_plan"]["items"]:
                rel_sub = _validate_rel_path(item["rel_path"])
                src = _assert_no_reparse_ancestors_and_within(approved_root, approved_root / rel_sub)
                dst = _assert_no_reparse_ancestors_and_within(staging_payload, staging_payload / rel_sub)
                _assert_no_nested_reparse(src)
                if not os.path.lexists(src):
                    raise FileNotFoundError(f"Planned source disappeared before staging: {src}")
                if os.path.lexists(dst):
                    raise RuntimeError(f"Destination already exists in staging: {dst}")

                record = {
                    "original_path": str(src),
                    "rel_path": item["rel_path"],
                    "staged_path": str(dst),
                    "size_bytes": item["size_bytes"],
                    "file_count": item["file_count"],
                    "item_type": item["item_type"],
                    "tier": item["tier"],
                    "reason": item["reason"],
                    "status": "staging_pending",
                    "staged_at_utc": format_utc(staged_at),
                    "review_after_utc": format_utc(review_after),
                }
                manifest["items"] = [
                    existing for existing in manifest["items"]
                    if norm_rel(existing.get("rel_path", "")) != norm_rel(item["rel_path"])
                ]
                manifest["items"].append(record)
                # Write-ahead manifest entry BEFORE moving on disk.
                _save_manifest(staging_dir, manifest)

                dst.parent.mkdir(parents=True, exist_ok=True)
                _assert_no_reparse_ancestors_and_within(staging_payload, dst)
                os.replace(src, dst)

                record["status"] = "staged"
                _save_manifest(staging_dir, manifest)
                moved.append(record)
    finally:
        if created_staging and os.path.lexists(staging_dir):
            if not (staging_dir / "TRASH_MANIFEST.json").exists() and not (staging_dir / "payload").exists():
                try:
                    (staging_dir / LOCK_FILENAME).unlink(missing_ok=True)
                except OSError:
                    pass
            try:
                staging_dir.rmdir()
            except OSError:
                pass

    return {
        "staged_count": len(moved),
        "staged_bytes": sum(m["size_bytes"] for m in moved),
        "staging_dir": str(staging_dir),
        "manifest_path": str(staging_dir / "TRASH_MANIFEST.json"),
    }


def get_status(
    staging_dir: Path,
    *,
    now: datetime | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    staging_dir = _assert_safe_dir_base(staging_dir, "staging_dir")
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
            "pending_anomalies": [],
            "reminder": "No staging manifest found yet.",
        }
    manifest = _load_manifest(staging_dir)
    approved_root = _validate_manifest_context(manifest, staging_dir, root=root)
    items, anomalies, _ = _reconcile_manifest(manifest, staging_dir, approved_root, mutate=False)
    total_bytes = sum(int(i["size_bytes"]) for i in items)
    expired = [i for i in items if now_dt >= parse_utc(i["review_after_utc"])]
    active = [i for i in items if now_dt < parse_utc(i["review_after_utc"])]
    reminder = (
        f"{len(expired)} item(s) have reached review_after_utc; inspect and run --purge-expired --confirm-purge if ready."
        if expired
        else "All staged items are still within the retention window; remember to review before purging."
    )
    if anomalies:
        incomplete_purges = [a for a in anomalies if a.get("issue") == "purge_incomplete"]
        if incomplete_purges:
            reminder = (
                f"{reminder} ({len(anomalies)} manifest anomaly/anomalies require inspection: "
                f"{len(incomplete_purges)} incomplete purge(s); run --purge-expired --confirm-purge to finish cleanup)"
            )
        else:
            reminder = f"{reminder} ({len(anomalies)} manifest anomaly/anomalies require inspection)"
    return {
        "staging_dir": str(staging_dir),
        "manifest_exists": True,
        "staged_count": len(items),
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024 ** 3), 4),
        "expired_count": len(expired),
        "active_count": len(active),
        "pending_anomalies": anomalies,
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


def restore_items(
    staging_dir: Path,
    item_selector: str | None = None,
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    staging_dir = _assert_safe_dir_base(staging_dir, "staging_dir")
    staging_payload = staging_dir / "payload"
    if not os.path.lexists(staging_dir):
        raise FileNotFoundError(f"TRASH_MANIFEST.json not found in {staging_dir}")

    with _staging_lock(staging_dir):
        manifest = _load_manifest(staging_dir)
        approved_root = _validate_manifest_context(manifest, staging_dir, root=root)
        active_items, anomalies, changed = _reconcile_manifest(manifest, staging_dir, approved_root, mutate=True)
        if changed:
            _save_manifest(staging_dir, manifest)

        blocking_anomalies = [a for a in anomalies if a.get("issue") != "purge_incomplete"]
        purge_anomalies = [a for a in anomalies if a.get("issue") == "purge_incomplete"]
        active_rels = {norm_rel(i["rel_path"]) for i in active_items}

        if item_selector is not None:
            sel_norm = norm_rel(item_selector).casefold()
            sel_abs = os.path.abspath(item_selector).casefold()
            for it in manifest.get("items", []):
                orig_p, staged_p = _reconstruct_item_paths(it, approved_root, staging_payload)
                assert orig_p is not None
                if (
                    norm_rel(it["rel_path"]).casefold() == sel_norm
                    or os.path.abspath(orig_p).casefold() == sel_abs
                    or os.path.abspath(staged_p).casefold() == sel_abs
                ):
                    if norm_rel(it["rel_path"]) not in active_rels:
                        st_val = it.get("status", "unknown")
                        raise RuntimeError(
                            f"Refusing to restore {item_selector!r}: item is in non-restorable state {st_val!r} "
                            "(incomplete purge cannot be restored; run --purge-expired --confirm-purge to finish cleanup)."
                        )
            selected = []
            for i in active_items:
                orig_p, staged_p = _reconstruct_item_paths(i, approved_root, staging_payload)
                assert orig_p is not None
                if (
                    norm_rel(i["rel_path"]).casefold() == sel_norm
                    or os.path.abspath(orig_p).casefold() == sel_abs
                    or os.path.abspath(staged_p).casefold() == sel_abs
                ):
                    selected.append(i)
            if not selected:
                raise KeyError(f"No staged item matched --item={item_selector!r}")
            skipped_anomalies: list[dict[str, Any]] = []
        else:
            if blocking_anomalies:
                raise RuntimeError(f"Unresolved staging manifest anomalies detected: {blocking_anomalies[0]}")
            selected = list(active_items)
            skipped_anomalies = list(purge_anomalies)

        # Validate all reconstructed sources/destinations and full ancestor chains before moving anything.
        validated_pairs: list[tuple[dict[str, Any], Path, Path]] = []
        for it in selected:
            dst, src = _reconstruct_item_paths(it, approved_root, staging_payload)
            assert dst is not None
            _assert_no_nested_reparse(src)
            if not os.path.lexists(src):
                raise FileNotFoundError(f"Staged payload missing: {src}")
            if os.path.lexists(dst):
                raise FileExistsError(f"Restore destination already exists: {dst}")
            if not same_volume(src, dst):
                raise RuntimeError(f"Refusing cross-volume restore: {src} -> {dst}")
            validated_pairs.append((it, src, dst))

        restored: list[dict[str, Any]] = []
        for it, src, dst in validated_pairs:
            # Re-verify boundaries and persist 'restoring' intent BEFORE os.replace.
            dst, src = _reconstruct_item_paths(it, approved_root, staging_payload)
            assert dst is not None
            it["status"] = "restoring"
            _save_manifest(staging_dir, manifest)

            dst.parent.mkdir(parents=True, exist_ok=True)
            _assert_no_reparse_ancestors_and_within(approved_root, dst)
            os.replace(src, dst)
            _cleanup_empty_staging_parents(src, staging_dir)

            restored_record = {
                **it,
                "status": "restored",
                "action": "restored",
                "action_at_utc": format_utc(utc_now()),
            }
            manifest["items"] = [
                existing for existing in manifest["items"]
                if norm_rel(existing.get("rel_path", "")) != norm_rel(it["rel_path"])
            ]
            manifest.setdefault("history", []).append(restored_record)
            _save_manifest(staging_dir, manifest)
            restored.append(restored_record)

    return {
        "restored_count": len(restored),
        "restored": restored,
        "skipped_anomalies": skipped_anomalies,
    }


restore_staged = restore_items


def purge_expired(
    staging_dir: Path,
    *,
    confirm_purge: bool = False,
    now: datetime | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    staging_dir = _assert_safe_dir_base(staging_dir, "staging_dir")
    staging_payload = staging_dir / "payload"
    now_dt = (now or utc_now()).astimezone(timezone.utc)
    if not os.path.lexists(staging_dir):
        return {"expired_count": 0, "purged_count": 0, "expired": [], "confirmed": confirm_purge}

    with _staging_lock(staging_dir):
        mf = staging_dir / "TRASH_MANIFEST.json"
        if not mf.exists():
            return {"expired_count": 0, "purged_count": 0, "expired": [], "confirmed": confirm_purge}

        manifest = _load_manifest(staging_dir)
        approved_root = _validate_manifest_context(manifest, staging_dir, root=root)
        active_items, anomalies, changed = _reconcile_manifest(manifest, staging_dir, approved_root, mutate=confirm_purge)
        if confirm_purge and changed:
            _save_manifest(staging_dir, manifest)

        blocking_anomalies = [a for a in anomalies if a.get("issue") != "purge_incomplete"]
        if blocking_anomalies:
            raise RuntimeError(f"Unresolved staging manifest anomalies detected: {blocking_anomalies[0]}")

        expired = [i for i in active_items if now_dt >= parse_utc(i["review_after_utc"])]
        incomplete_purging: list[dict[str, Any]] = []
        for it in manifest.get("items", []):
            if it.get("status") == "purging":
                _, sp = _reconstruct_item_paths(it, approved_root, staging_payload)
                if os.path.lexists(sp):
                    incomplete_purging.append(it)
        targets = [*expired, *incomplete_purging]

        # Always reconstruct & validate payload boundaries/ancestors even for dry purge listing.
        validated_targets: list[tuple[dict[str, Any], Path]] = []
        for it in targets:
            _, sp = _reconstruct_item_paths(it, approved_root, staging_payload)
            _assert_no_nested_reparse(sp)
            validated_targets.append((it, sp))

        if not confirm_purge:
            return {
                "expired_count": len(targets),
                "purged_count": 0,
                "expired": targets,
                "confirmed": False,
                "resumed_purging_count": len(incomplete_purging),
            }

        purged: list[dict[str, Any]] = []
        for it, sp in validated_targets:
            _, sp = _reconstruct_item_paths(it, approved_root, staging_payload)
            _assert_no_nested_reparse(sp)
            if it.get("status") != "purging":
                it["status"] = "purging"
                _save_manifest(staging_dir, manifest)

            if os.path.lexists(sp):
                if sp.is_dir() and not is_reparse_point(sp):
                    shutil.rmtree(sp)
                else:
                    sp.unlink()
                _cleanup_empty_staging_parents(sp, staging_dir)
            purged_record = {
                **it,
                "status": "purged",
                "action": "purged",
                "action_at_utc": format_utc(now_dt),
            }
            manifest["items"] = [
                existing for existing in manifest["items"]
                if norm_rel(existing.get("rel_path", "")) != norm_rel(it["rel_path"])
            ]
            _append_history_once(manifest, purged_record)
            _save_manifest(staging_dir, manifest)
            purged.append(purged_record)

    return {
        "expired_count": len(targets),
        "purged_count": len(purged),
        "expired": targets,
        "confirmed": True,
        "resumed_purging_count": len(incomplete_purging),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=None, help="Repository root to scan / restore against (default: d:\\BBNC\\LF_calibration_v2)")
    parser.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING_DIR, help="Same-volume staging directory")
    parser.add_argument("--retention-days", type=int, default=DEFAULT_RETENTION_DAYS, help="Retention window in days")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--dry-run", action="store_true", help="Read-only scan & plan (default)")
    mode_group.add_argument("--apply", action="store_true", help="Stage SAFE_DELETE items (requires --confirm-stage)")
    mode_group.add_argument("--status", action="store_true", help="Show staged trash status from TRASH_MANIFEST.json")
    mode_group.add_argument("--restore", action="store_true", help="Restore staged items back to original paths")
    mode_group.add_argument("--purge-expired", action="store_true", help="List expired staged items (delete only with --confirm-purge)")
    parser.add_argument("--report-json", type=Path, default=None, help="Optional output path for JSON dry-run plan")
    parser.add_argument("--report-md", type=Path, default=None, help="Optional output path for Markdown dry-run plan")
    parser.add_argument("--confirm-stage", action="store_true", help="Explicit confirmation required with --apply")
    parser.add_argument("--item", type=str, default=None, help="Specific rel_path/original_path/staged_path for --restore")
    parser.add_argument("--confirm-purge", action="store_true", help="Explicit confirmation to delete expired items")
    parser.add_argument("--now-utc", type=str, default=None, help="Override UTC timestamp (ISO-8601) for testing/status")
    args = parser.parse_args(argv)

    now_dt = parse_utc(args.now_utc) if args.now_utc else None
    effective_root = args.root if args.root is not None else DEFAULT_ROOT

    if args.status:
        st = get_status(args.staging_dir, now=now_dt, root=args.root)
        print(
            f"status: staged={st['staged_count']} total_bytes={st['total_bytes']} "
            f"({st['total_gib']:.4f} GiB) expired={st['expired_count']} active={st['active_count']}\n"
            f"reminder: {st['reminder']}"
        )
        for anom in st["pending_anomalies"]:
            print(f"anomaly: rel_path={anom.get('rel_path')} status={anom.get('status')} issue={anom.get('issue')}")
        return 0

    if args.restore:
        res = restore_items(args.staging_dir, item_selector=args.item, root=effective_root)
        print(f"restored {res['restored_count']} item(s) from {args.staging_dir}")
        for anom in res.get("skipped_anomalies", []):
            print(
                f"skipped anomaly: rel_path={anom.get('rel_path')} status={anom.get('status')} "
                f"issue={anom.get('issue')} (run --purge-expired --confirm-purge to finish cleanup)"
            )
        return 0

    if args.purge_expired:
        res = purge_expired(args.staging_dir, confirm_purge=args.confirm_purge, now=now_dt, root=args.root)
        print(f"expired={res['expired_count']} purged={res['purged_count']} confirmed={res['confirmed']}")
        for it in res["expired"]:
            status_note = f", status={it['status']}" if it.get("status") == "purging" else ""
            print(f"  - {it['rel_path']} ({it['size_bytes']} B, review_after={it['review_after_utc']}{status_note})")
        if res["expired_count"] > 0 and not args.confirm_purge:
            print("Dry listing only: pass --confirm-purge to permanently delete expired items.")
        return 0

    if args.apply:
        if not args.confirm_stage:
            print("Refusing --apply without --confirm-stage. Zero files moved.", file=sys.stderr)
            return 2
        res = apply_staging(effective_root, args.staging_dir, retention_days=args.retention_days, now=now_dt)
        print(
            f"staged {res['staged_count']} item(s) ({res['staged_bytes']} B) -> {res['staging_dir']}"
        )
        return 0

    # Default: strictly read-only --dry-run
    plan = build_plan(effective_root, args.staging_dir)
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
