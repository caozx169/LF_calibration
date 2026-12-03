"""Reversible, zero-copy migration tool from legacy fragmented directories to
the session-less topic layout (``<YYYYMMDD>_<topic>/{raw,analysis,cache}``).

Defaults strictly to read-only ``--dry-run`` planning. Mutating disk requires
``--apply --confirm``, uses same-volume no-clobber moves, writes a complete
per-file write-ahead ``MIGRATION_MAP.json``, verifies byte/file conservation
and ``CaptureStore(target).read_records(strict=True)``, and supports full
lossless reversal via ``--rollback --map <MIGRATION_MAP.json> --confirm``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import sys
import tarfile
import tempfile
from typing import Any, Iterable, Sequence

# Flat-folder / standalone import guard so this script runs identically on
# workstation (repo checkout) and P16Gen2 (standalone copy next to lf_common).
_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent, _HERE.parent.parent):
    if (_cand / "lf_common").is_dir() or (_cand / "capture_store.py").is_file():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

try:
    from lf_common.capture_store import (
        CaptureStore,
        format_utc,
        parse_utc,
        resolve_camera_identity,
        utc_now,
    )
except ImportError:  # pragma: no cover - single-file fallback next to capture_store.py
    from capture_store import (  # type: ignore[no-redef]
        CaptureStore,
        format_utc,
        parse_utc,
        resolve_camera_identity,
        utc_now,
    )

SCHEMA_VERSION = "1.0"
FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
WINDOWS_PATH_LIMIT = 245
P16_TZ = timezone(timedelta(hours=8))

RAW_IMAGE_EXTS: frozenset[str] = frozenset({".tif", ".tiff", ".raw", ".bmp"})
STATION_SIDECAR_EXTS: frozenset[str] = frozenset({".npz", ".jpg", ".jpeg", ".png", ".json"})
BATCH_ANALYSIS_NAMES: frozenset[str] = frozenset({
    "capture_note.txt",
    "dark_summary.json",
    "white_matrix_summary.json",
    "white_focus_summary.json",
    "white_zoom_summary.json",
    "fov_lidar_summary.json",
    "scan_summary.json",
    "manifest.json",
    "manifest.jsonl",
    "session_manifest.jsonl",
    "capture_manifest.json",
    "samples.jsonl",
    "records.json",
    "measurements.csv",
    "timeseries.csv",
    "summary.json",
    "study_ab_meta.json",
    "study_audit_report.json",
    "turbulence_report.png",
    "master_float32.npy",
    "white_meta.json",
    "white_net_f32.npy",
    "mla_centers_refined.npy",
    "mla_centers_9x9_20261201.npy",
})

_PIC_TS_RE = re.compile(r"Pic_(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{3})?")
_YMD_HMS_RE = re.compile(r"(202\d)(\d{2})(\d{2})[_T](\d{2})(\d{2})(\d{2})(?:Z)?")
_ZOOM_RE = re.compile(r"(?:^|[_/])z(\d{4,6})(?:$|[_/.])", re.I)
_FOCUS_RE = re.compile(r"(?:^|[_/])f[_]?(\d{4,6})(?:$|[_/.])", re.I)
_EXP_MS_RE = re.compile(r"(?:exp[_]?|_)(\d{2,5})ms(?:$|[_/.])", re.I)
_APERTURE_RE = re.compile(r"(?:^|[_/])(F\d+(?:\.\d+)?)(?:$|[_/.])")
_SAFE_PART_RE = re.compile(r"[^A-Za-z0-9._-]+")


def norm_rel(p: str | Path) -> str:
    return str(p).replace("\\", "/").strip("/")


def _safe_rel(name: str) -> Path:
    parts = name.split("/")
    if any(not p or p.endswith((".", " ")) or "\\" in p or ":" in p or
           PureWindowsPath(p).is_reserved() or any(ord(c) < 32 or c in '<>"|?*' for c in p)
           for p in parts):
        raise ValueError(f"Unsafe relative path: {name!r}")
    return Path(*parts)


def _checked(path: Path) -> Path:
    for parent in (path, *path.parents):
        if is_reparse_point(parent):
            raise ValueError(f"Linked path refused: {parent}")
    return path


def is_reparse_point(path: Path) -> bool:
    try:
        if os.path.islink(path):
            return True
        st = os.lstat(path)
        return bool(getattr(st, "st_file_attributes", 0) & FILE_ATTRIBUTE_REPARSE_POINT)
    except OSError:
        return False


def same_volume(a: Path, b: Path) -> bool:
    da = os.path.splitdrive(os.path.abspath(a))[0].casefold()
    db = os.path.splitdrive(os.path.abspath(b))[0].casefold()
    if os.name == "nt":
        return bool(da) and da == db
    return os.stat(a.parent if not a.exists() else a).st_dev == os.stat(b.parent if not b.exists() else b).st_dev


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sha256_stream(stream: Any) -> str:
    h = hashlib.sha256()
    while True:
        chunk = stream.read(1024 * 1024)
        if not chunk:
            break
        h.update(chunk)
    return h.hexdigest()


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fh:
        tmp = Path(fh.name)
        try:
            fh.write(text.encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fh.close()
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_json_atomic(path: Path, obj: Any) -> None:
    _write_text_atomic(path, json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _slug(text: str, max_len: int = 48) -> str:
    s = _SAFE_PART_RE.sub("_", text.strip()).strip("._-")
    if not s:
        return "item"
    return s[:max_len].rstrip("._-") or "item"


def _iter_regular_files(base: Path) -> list[Path]:
    """Enumerate all non-reparse regular files under ``base`` deterministically."""
    _checked(base)
    if base.is_file():
        return [base]
    out: list[Path] = []
    def fail(exc: OSError) -> None:
        raise exc
    for r, ds, fs in os.walk(base, followlinks=False, onerror=fail):
        rp = Path(r)
        if is_reparse_point(rp):
            raise RuntimeError(f"Refusing nested reparse-point directory: {rp}")
        ds[:] = sorted(ds)
        for d in ds:
            if is_reparse_point(rp / d):
                raise RuntimeError(f"Refusing nested reparse-point directory: {rp / d}")
        for fn in sorted(fs):
            fp = rp / fn
            if is_reparse_point(fp):
                raise RuntimeError(f"Refusing reparse-point file: {fp}")
            if not fp.is_file():
                raise RuntimeError(f"Unexpected non-regular file: {fp}")
            out.append(fp)
    return out


# ---------------------------------------------------------------------------
# Authoritative batch specifications (aligned with data_reorg_backtrack_plan)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WorkstationMapping:
    batch: str
    target_topic: str
    sources: tuple[tuple[str, str], ...]  # (src_rel_under_root, filename_prefix_in_analysis)
    keep_root_capture_note_from: str | None = None


WORKSTATION_MAPPINGS: tuple[WorkstationMapping, ...] = (
    # W1: 13 legacy paths explicitly named by ACTIVE_KEEP_IN_PLACE_DIRS.
    WorkstationMapping(
        batch="W1",
        target_topic="runs/20261130_dual_white_matrix",
        sources=(
            ("runs/20261130_white_matrix_9x8", "m13_"),
            ("runs/20261130_white_matrix_9x8_9x9", "m9_"),
        ),
    ),
    WorkstationMapping(
        batch="W1",
        target_topic="runs/20261130_dual_board2",
        sources=(
            ("runs/20261130_board2_quad_30m", "m13_quad_"),
            ("runs/20261130_board2_quad_30m_9x9", "m9_quad_"),
            ("runs/20261130_board2_fov_lidar_30m", "m13_fov_"),
            ("runs/20261130_board2_fov_lidar_30m_9x9", "m9_fov_"),
        ),
    ),
    WorkstationMapping(
        batch="W1",
        target_topic="runs/20261130_dual_board3",
        sources=(
            ("runs/20261130_board3_main_30m", "m13_main_"),
            ("runs/20261130_board3_main_30m_9x9", "m9_main_"),
            ("runs/20261130_board3_rot90_30m", "m13_rot90_"),
            ("runs/20261130_board3_rot90_30m_9x9", "m9_rot90_"),
        ),
    ),
    WorkstationMapping(
        batch="W1",
        target_topic="runs/20261130_dual_corridor45m",
        sources=(
            ("runs/20261130_corridor_range_45m", "m13_"),
            ("runs/20261130_corridor_range_45m_9x9", "m9_"),
        ),
    ),
    WorkstationMapping(
        batch="W1",
        target_topic="runs/20261130_m9_bringup_qa",
        sources=(("runs/20261130_9x9_qa", ""),),
    ),
    # W2: 4 12/01-12/02 lightweight QA mirrors aligned to P16Gen2 topic IDs
    WorkstationMapping(
        batch="W2",
        target_topic="runs/20261201_m9_4f_100m_b1",
        sources=(("runs/20261201_4f_9x9_b1", ""),),
    ),
    WorkstationMapping(
        batch="W2",
        target_topic="runs/20261201_m9_pupil_white",
        sources=(("runs/20261201_pupil_white_9x9", ""),),
        keep_root_capture_note_from="runs/20261201_pupil_white_9x9/capture_note.txt",
    ),
    WorkstationMapping(
        batch="W2",
        target_topic="runs/20261202_m9_rgb_white",
        sources=(("runs/20261202_expA_rgb_white_9x9", ""),),
        keep_root_capture_note_from="runs/20261202_expA_rgb_white_9x9/capture_note.txt",
    ),
    WorkstationMapping(
        batch="W2",
        target_topic="runs/20261202_m9_pupil_edge",
        sources=(("runs/20261202_expB_pupil_edge_9x9", ""),),
        keep_root_capture_note_from="runs/20261202_expB_pupil_edge_9x9/capture_note.txt",
    ),
)


@dataclass(frozen=True)
class P16SourceSpec:
    rel_path: str
    camera_sn: str | None
    default_role: str
    bucket: str
    kind: str = "raw_and_analysis"  # "raw_and_analysis" | "analysis_only" | "cache_only" | "single_file_analysis"
    tag_prefix: str = ""
    lens: str | None = None


@dataclass(frozen=True)
class P16TopicMapping:
    batch: str
    target_topic: str
    sources: tuple[P16SourceSpec, ...]


P16_EMPTY_DIRS_P0: tuple[str, ...] = (
    "20261201/pupil_white_9x9_20261201_165352_CFR24070002",
    "数据2",
)

P16_TAR_CARVE_OUTS_P0: tuple[tuple[str, str], ...] = (
    ("20261130_cache/chunk1_white_atlas_lidar_meta.tar", "20261130_cache/chunk1"),
    ("20261130_cache/chunk2_raw_rois_13x13.tar", "20261130_cache/chunk2_13x13"),
    ("20261130_cache/chunk2_raw_rois_13x13_slim.tar", "20261130_cache/chunk2_13x13_slim"),
    ("20261130_cache/chunk2_raw_rois_9x9.tar", "20261130_cache/chunk2_9x9"),
    ("20261130_cache/chunk2_raw_rois_9x9_slim.tar", "20261130_cache/chunk2_9x9_slim"),
)

P16_TOPIC_MAPPINGS: tuple[P16TopicMapping, ...] = (
    # ---------------- Batch P1: 2026-11-30 Dual-Camera ----------------
    P16TopicMapping(
        batch="P1",
        target_topic="20261130_dual_white_matrix",
        sources=(
            P16SourceSpec("20261130/white_matrix_9x8_20261130_214941_CFR24070004", "CFR24070004", "white", "m13", tag_prefix="white_matrix", lens="Nikon_70_200E"),
            P16SourceSpec("20261130/white_matrix_9x8_9x9_20261201_020216_CFR24070002", "CFR24070002", "white", "m9", tag_prefix="white_matrix", lens="Nikon_70_200E"),
        ),
    ),
    P16TopicMapping(
        batch="P1",
        target_topic="20261130_dual_board2",
        sources=(
            P16SourceSpec("20261130/board2_quad_30m_20261130_224530_CFR24070004", "CFR24070004", "data", "m13_quad", tag_prefix="quad", lens="Nikon_70_200E"),
            P16SourceSpec("20261130/board2_quad_9x9_30m_20261201_023121_CFR24070002", "CFR24070002", "data", "m9_quad", tag_prefix="quad", lens="Nikon_70_200E"),
            P16SourceSpec("20261130/board2_fov_lidar_30m_20261130_230818_CFR24070004", "CFR24070004", "data", "m13_fov", tag_prefix="fov_lidar", lens="Nikon_70_200E"),
            P16SourceSpec("20261130/board2_fov_lidar_30m_9x9_20261201_CFR24070002", "CFR24070002", "data", "m9_fov", tag_prefix="fov_lidar", lens="Nikon_70_200E"),
            P16SourceSpec("20261130/qa_9x9_b2_preview.jpg", "CFR24070002", "bringup", "qa_loose", kind="single_file_analysis"),
        ),
    ),
    P16TopicMapping(
        batch="P1",
        target_topic="20261130_dual_board3",
        sources=(
            P16SourceSpec("20261130/board3_main_30m_20261130_222829_CFR24070004", "CFR24070004", "data", "m13_main", tag_prefix="main", lens="Nikon_70_200E"),
            P16SourceSpec("20261130/board3_main_9x9_30m_20261201_022224_CFR24070002", "CFR24070002", "data", "m9_main", tag_prefix="main", lens="Nikon_70_200E"),
            P16SourceSpec("20261130/board3_rot90_30m_20261130_224007_CFR24070004", "CFR24070004", "data", "m13_rot90", tag_prefix="rot90", lens="Nikon_70_200E"),
            P16SourceSpec("20261130/board3_rot90_9x9_30m_20261201_021810_CFR24070002", "CFR24070002", "data", "m9_rot90", tag_prefix="rot90", lens="Nikon_70_200E"),
            P16SourceSpec("20261130/qa_9x9_b3_main_preview.jpg", "CFR24070002", "bringup", "qa_loose", kind="single_file_analysis"),
            P16SourceSpec("20261130/qa_9x9_b3_preview.jpg", "CFR24070002", "bringup", "qa_loose", kind="single_file_analysis"),
            P16SourceSpec("20261130/qa_raw_bbox_scout.jpg", None, "bringup", "qa_loose", kind="single_file_analysis"),
        ),
    ),
    P16TopicMapping(
        batch="P1",
        target_topic="20261130_dual_corridor45m",
        sources=(
            P16SourceSpec("20261130/corridor_range_45m_20261201_000615_CFR24070004", "CFR24070004", "data", "m13", tag_prefix="corridor45m", lens="Nikon_70_200E"),
            P16SourceSpec("20261130/corridor_range_45m_9x9_20261201_CFR24070002", "CFR24070002", "data", "m9", tag_prefix="corridor45m", lens="Nikon_70_200E"),
        ),
    ),
    P16TopicMapping(
        batch="P1",
        target_topic="20261130_m13_white_thermal",
        sources=(
            P16SourceSpec("20261130/white_thermal_30m_20261130_194504_CFR24070004", "CFR24070004", "white", "m13_thermal", kind="analysis_only"),
        ),
    ),
    # ---------------- Batch P2: 2026-12-01 & 2026-12-02 9x9 ----------------
    P16TopicMapping(
        batch="P2",
        target_topic="20261201_m9_dark_pla_cap",
        sources=(
            P16SourceSpec("20261201/dark_9x9_pla_cap_20261201_155755_CFR24070002", "CFR24070002", "dark", "bare", tag_prefix="bare", lens="Nikon_70_200E"),
            P16SourceSpec("20261201/dark_9x9_pla_cap_covered_20261201_162407_CFR24070002", "CFR24070002", "dark", "covered", tag_prefix="covered", lens="Nikon_70_200E"),
        ),
    ),
    P16TopicMapping(
        batch="P2",
        target_topic="20261201_m9_pupil_white",
        sources=(
            P16SourceSpec("20261201/pupil_white_9x9_20261201_170003_CFR24070002", "CFR24070002", "white", "pupil_white", tag_prefix="pupil", lens="Nikon_70_200E"),
            P16SourceSpec("20261201/_white_probe", "CFR24070002", "bringup", "white_probe", kind="analysis_only"),
            P16SourceSpec("20261201/_cache_for_local_9x9", "CFR24070002", "data", "local_9x9", kind="cache_only"),
            P16SourceSpec("20261201/_live_probe.jpg", "CFR24070002", "bringup", "probes", kind="single_file_analysis"),
            P16SourceSpec("20261201/_viewer_live_verify.jpg", "CFR24070002", "bringup", "probes", kind="single_file_analysis"),
        ),
    ),
    P16TopicMapping(
        batch="P2",
        target_topic="20261201_m9_4f_100m_b1",
        sources=(
            P16SourceSpec("20261201/b1_9x9_4f_campaign", "CFR24070002", "data", "b1_campaign", tag_prefix="b1", lens="Nikon_70_200E"),
            P16SourceSpec("20261201/_4f_bringup", "CFR24070002", "bringup", "bringup", tag_prefix="bringup", lens="Nikon_70_200E"),
        ),
    ),
    P16TopicMapping(
        batch="P2",
        target_topic="20261202_m9_rgb_white",
        sources=(
            P16SourceSpec("20261202/expA_rgb_white_9x9_20261202_135916_CFR24070002", "CFR24070002", "white", "expA", tag_prefix="rgb", lens="Nikon_70_200E"),
            P16SourceSpec("20261202/cache_expAB_9x9", "CFR24070002", "data", "expAB_9x9", kind="cache_only"),
        ),
    ),
    P16TopicMapping(
        batch="P2",
        target_topic="20261202_m9_pupil_edge",
        sources=(
            P16SourceSpec("20261202/expB_pupil_edge_9x9", "CFR24070002", "data", "expB", tag_prefix="edge", lens="Nikon_70_200E"),
        ),
    ),
    P16TopicMapping(
        batch="P2",
        target_topic="20261202_m9_4f_fast_sweep",
        sources=(
            P16SourceSpec("20261202/4f_fast_sweep", "CFR24070002", "data", "fast_sweep", tag_prefix="fast_sweep", lens="Nikon_70_200E"),
        ),
    ),
    P16TopicMapping(
        batch="P2",
        target_topic="20261202_m9_turbulence",
        sources=(
            P16SourceSpec("20261202/turbulence_obs", "CFR24070002", "data", "turbulence", tag_prefix="turb", lens="Nikon_70_200E"),
        ),
    ),
    # ---------------- Batch P3: 2026-11-25 / 11-26 / 11-27 13x13 ----------------
    P16TopicMapping(
        batch="P3",
        target_topic="20261126_m13_circle_lidar",
        sources=(
            P16SourceSpec("20261125/lf_lidar_circle_20261126", "CFR24070004", "data", "circle_lidar", tag_prefix="circle", lens="Nikon_70_200E"),
            P16SourceSpec("20261125/lidar_target_ab", "CFR24070004", "data", "lidar_target_ab", tag_prefix="lidar_ab", lens="Nikon_70_200E"),
            P16SourceSpec("20261125/lf_lidar_circle_20261126_analysis", "CFR24070004", "data", "analysis_v1", kind="analysis_only"),
            P16SourceSpec("20261125/lf_lidar_circle_20261126_crosstalk13x13", "CFR24070004", "data", "crosstalk13x13", kind="analysis_only"),
            P16SourceSpec("20261125/lf_lidar_circle_20261126_eval_v2", "CFR24070004", "data", "eval_v2", kind="analysis_only"),
        ),
    ),
    P16TopicMapping(
        batch="P3",
        target_topic="20261125_m13_200mm_calib",
        sources=(
            P16SourceSpec("20261125/checker", "CFR24070004", "data", "checker", tag_prefix="checker", lens="Nikon_70_200E"),
            P16SourceSpec("20261125/calib_200mm_cross5x5", "CFR24070004", "data", "calib_200mm_cross5x5", kind="analysis_only"),
            P16SourceSpec("20261125/eval_pack_a1003", "CFR24070004", "data", "eval_pack_a1003", kind="analysis_only"),
            P16SourceSpec("20261125/eval_pack_a1003_build.py", "CFR24070004", "data", "scripts", kind="single_file_analysis"),
            P16SourceSpec("20261125_70_200_mono12/checkerboard_200mm_acceptance", "CFR24070004", "data", "checkerboard_200mm_acceptance", tag_prefix="cb_accept", lens="Nikon_70_200E"),
            P16SourceSpec("20261125_70_200_mono12/checkerboard_fixed_study", "CFR24070004", "data", "checkerboard_fixed_study", tag_prefix="cb_study", lens="Nikon_70_200E"),
            P16SourceSpec("20261125_70_200_mono12/dark", "CFR24070004", "dark", "dark", tag_prefix="dark", lens="Nikon_70_200E"),
            P16SourceSpec("20261125_70_200_mono12/white", "CFR24070004", "white", "white", tag_prefix="white", lens="Nikon_70_200E"),
            P16SourceSpec("20261125_70_200_mono12/vr_and_powercycle_test", "CFR24070004", "data", "vr_and_powercycle_test", tag_prefix="vr_test", lens="Nikon_70_200E"),
        ),
    ),
    P16TopicMapping(
        batch="P3",
        target_topic="20261127_m13_4f_100m",
        sources=(
            P16SourceSpec("20261127/lf_lidar_4f_100m", "CFR24070004", "data", "lf_lidar_4f_100m", tag_prefix="main", lens="Nikon_70_200E"),
            P16SourceSpec("20261127/lf_lidar_4f_100m_audit", "CFR24070004", "data", "lf_lidar_4f_100m_audit", kind="analysis_only"),
            P16SourceSpec("20261127/lf_lidar_4f_100m_eval", "CFR24070004", "data", "lf_lidar_4f_100m_eval", kind="analysis_only"),
            P16SourceSpec("20261127/lf_lidar_4f_focus_32560", "CFR24070004", "data", "lf_lidar_4f_focus_32560", tag_prefix="focus_32560", lens="Nikon_70_200E"),
            P16SourceSpec("20261127/lf_lidar_4f_focus_32560_eval", "CFR24070004", "data", "lf_lidar_4f_focus_32560_eval", kind="analysis_only"),
            P16SourceSpec("20261127/lf_lidar_4f_focus_test", "CFR24070004", "data", "lf_lidar_4f_focus_test", tag_prefix="focus_test", lens="Nikon_70_200E"),
            P16SourceSpec("20261127/lf_lidar_4f_focus_test_eval", "CFR24070004", "data", "lf_lidar_4f_focus_test_eval", kind="analysis_only"),
            P16SourceSpec("20261127/remount_check", "CFR24070004", "anchor", "remount_check", tag_prefix="remount", lens="Nikon_70_200E"),
        ),
    ),
    P16TopicMapping(
        batch="P3",
        target_topic="20261127_m13_focus_zoom_30m",
        sources=(
            P16SourceSpec("20261127/focus_zoom_scan_30m", "CFR24070004", "data", "focus_zoom_scan_30m", tag_prefix="fz30m", lens="Nikon_70_200E"),
        ),
    ),
    # ---------------- Batch P4: Oct-Nov Legacy MER3 & ER-16 M9 ----------------
    P16TopicMapping(
        batch="P4",
        target_topic="20261015_mer3_checker_and_foam",
        sources=(
            P16SourceSpec("20261015", "MAE26070011", "data", "batch1", tag_prefix="batch1"),
            P16SourceSpec("20261015_2", "MAE26070011", "data", "batch2", tag_prefix="batch2"),
        ),
    ),
    P16TopicMapping(
        batch="P4",
        target_topic="20261015_m9_apertures_er16",
        sources=(
            P16SourceSpec("20261015_1", "CFR24070002", "white", "er16", tag_prefix="er16", lens="105mm_f2.8"),
        ),
    ),
    P16TopicMapping(
        batch="P4",
        target_topic="20261012_mer3_raw",
        sources=(
            P16SourceSpec("20261012", "MAE26070011", "data", "mer3_raw", tag_prefix="mer3"),
        ),
    ),
    P16TopicMapping(
        batch="P4",
        target_topic="20261012_bmp_capture",
        sources=(
            P16SourceSpec("20261012-1", None, "data", "bmp_capture", tag_prefix="bmp"),
        ),
    ),
    P16TopicMapping(
        batch="P4",
        target_topic="20261110_mer3_raw",
        sources=(
            P16SourceSpec("20261110", "MAE26070011", "data", "mer3_raw", tag_prefix="mer3"),
        ),
    ),
    P16TopicMapping(
        batch="P4",
        target_topic="20261116_mer3_apertures",
        sources=(
            P16SourceSpec("20261116", "MAE26070011", "data", "apertures", tag_prefix="mer3"),
        ),
    ),
    P16TopicMapping(
        batch="P4",
        target_topic="20261116_mer3_white_timeseries",
        sources=(
            P16SourceSpec("MER3_white_timeseries", "MAE26070011", "white", "timeseries", tag_prefix="white_ts"),
        ),
    ),
    P16TopicMapping(
        batch="P4",
        target_topic="20261117_mer3_raw",
        sources=(
            P16SourceSpec("20261117", "MAE26070011", "data", "mer3_raw", tag_prefix="mer3"),
        ),
    ),
)

# Shared derived refs inside 20261201_m9_4f_100m_b1 hoisted to analysis/refs/
_B1_SHARED_REF_BASENAMES: frozenset[str] = frozenset({
    "mla_centers_9x9_20261201.npy",
    "mla_centers_refined.npy",
    "white_net_f32.npy",
    "white_meta.json",
})


# ---------------------------------------------------------------------------
# Timestamp & metadata extraction helpers (strictly factual, never fabricated)
# ---------------------------------------------------------------------------

def _extract_time_from_name(text: str) -> tuple[datetime, str] | None:
    m = _PIC_TS_RE.search(text)
    if m:
        yr, mo, dy, hh, mm, ss = (int(m.group(i)) for i in range(1, 7))
        ms = int(m.group(7)) if m.group(7) else 0
        dt = datetime(yr, mo, dy, hh, mm, ss, ms * 1000, tzinfo=P16_TZ).astimezone(timezone.utc)
        return dt, "filename_pic_p16_utc8"
    m2 = _YMD_HMS_RE.search(text)
    if m2:
        yr, mo, dy, hh, mm, ss = (int(m2.group(i)) for i in range(1, 7))
        if m2.group(0).endswith("Z"):
            return datetime(yr, mo, dy, hh, mm, ss, tzinfo=timezone.utc), "filename_utc"
        dt = datetime(yr, mo, dy, hh, mm, ss, tzinfo=P16_TZ).astimezone(timezone.utc)
        return dt, "filename_ymd_hms_p16_utc8"
    return None


def _extract_meta_from_json(meta_path: Path) -> dict[str, Any]:
    try:
        data = json.loads(meta_path.read_bytes())
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid capture metadata {meta_path}") from exc
    if not isinstance(data, dict):
        return {}
    return _metadata(data, meta_path.name)


def _metadata(data: dict, filename: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    lf = data.get("lf") or {}
    frames = data.get("frames") or []
    times = lf.get("t_frames_unix") or data.get("t_frames_unix")
    if times:
        out.update(dt=datetime.fromtimestamp(times[0], timezone.utc), time_source=f"json:{filename}:t_frames_unix[0]")
    elif frames and isinstance(frames[0], dict) and frames[0].get("received_at_utc"):
        out.update(dt=parse_utc(frames[0]["received_at_utc"]), time_source=f"json:{filename}:frames[0].received_at_utc")
    for k in ("captured_at_utc", "utc_finished", "timestamp_utc", "created_at_utc", "time_utc"):
        if "dt" not in out and isinstance(data.get(k), str) and data[k].strip():
            try:
                out["dt"] = parse_utc(data[k])
                out["time_source"] = f"json:{filename}:{k}"
                break
            except ValueError:
                pass
    if "dt" not in out:
        for k in ("timestamp_local", "timestamp", "captured_at", "created_at"):
            v = data.get(k)
            if isinstance(v, str) and v.strip():
                try:
                    raw_dt = datetime.fromisoformat(v.strip().replace("Z", "+00:00"))
                    if raw_dt.tzinfo is None:
                        raw_dt = raw_dt.replace(tzinfo=P16_TZ)
                    out["dt"] = raw_dt.astimezone(timezone.utc)
                    out["time_source"] = f"json:{filename}:{k}"
                    break
                except ValueError:
                    pass

    def _num(val: Any) -> float | None:
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
        return None

    def _int(val: Any) -> int | None:
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        if isinstance(val, float) and val.is_integer():
            return int(val)
        return None

    cam = data.get("camera") if isinstance(data.get("camera"), dict) else {}
    settings = data.get("settings") or {}
    cam = {**lf, **cam}
    fmt = settings.get("PixelFormat")
    motors = data.get("motors") or data.get("motors_readonly") or {}
    temps = data.get("temps") if isinstance(data.get("temps"), dict) else (data.get("temperatures") if isinstance(data.get("temperatures"), dict) else {})

    exp_ms = _num(data.get("exp_ms_readback")) or _num(data.get("exposure_ms")) or _num(data.get("exp_ms")) or _num(cam.get("exp_ms"))
    if exp_ms is None and settings.get("ExposureTime") is not None:
        exp_ms = settings["ExposureTime"] / 1000
    if exp_ms is None and _num(data.get("exposure_us")) is not None:
        exp_ms = float(data["exposure_us"]) / 1000.0
    if exp_ms is not None:
        out["exp_ms"] = exp_ms
    for key, cands in (
        ("gain_db", (data.get("gain_db"), cam.get("gain_db"), settings.get("Gain"))),
        ("black_level", (data.get("black_level"), cam.get("black_level"), settings.get("BlackLevel"))),
        ("temp_sensor_c", (data.get("temp_sensor_c"), temps.get("Sensor"), temps.get("sensor_c"), data.get("sensor_temp_c"),
                           (data.get("temps_before") or {}).get("sensor_temp_c"), (data.get("sensor_temp_c_start_end") or [None])[0],
                           (data.get("telemetry") or {}).get("DeviceTemperature"))),
        ("temp_mainboard_c", (data.get("temp_mainboard_c"), temps.get("Mainboard"), temps.get("mainboard_c"), data.get("mainboard_temp_c"))),
    ):
        for c in cands:
            v = _num(c)
            if v is not None:
                out[key] = v
                break
    for key, cands in (
        ("zoom_pos", (data.get("zoom_step"), data.get("zoom_pos"), data.get("zoom"), motors.get("zoom_pos"), motors.get("zoom") if not isinstance(motors.get("zoom"), dict) else motors.get("zoom", {}).get("pos"))),
        ("focus_pos", (data.get("focus_step"), data.get("focus_pos"), data.get("focus"), motors.get("focus_pos"), motors.get("focus") if not isinstance(motors.get("focus"), dict) else motors.get("focus", {}).get("pos"))),
    ):
        for c in cands:
            v = _int(c)
            if v is not None:
                out[key] = v
                break
    for key, cands in (
        ("pixel_format", (data.get("pixel_format"), cam.get("pixel_format"), fmt[-1] if isinstance(fmt, list) else fmt)),
        ("camera_sn", (data.get("camera_sn"), cam.get("sn"), cam.get("serial"), settings.get("DeviceSerialNumber"))),
        ("note", (data.get("note"),)),
    ):
        for c in cands:
            if isinstance(c, str) and c.strip():
                out[key] = c.strip()
                break
    return out


def _parse_p16_dt(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        raw_dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if raw_dt.tzinfo is None:
            raw_dt = raw_dt.replace(tzinfo=P16_TZ)
        return raw_dt.astimezone(timezone.utc)
    except ValueError:
        pass
    hit = _extract_time_from_name(text)
    return hit[0] if hit is not None else None


def _summary_metadata(source: Path) -> dict[str, dict]:
    """Key batch facts by original station directory or original relative image path."""
    result: dict[str, dict] = {}
    for name in ("dark_summary.json", "scan_summary.json", "white_matrix_summary.json", "fov_lidar_summary.json"):
        path = source / name
        if not path.is_file():
            continue
        data = json.loads(path.read_bytes())
        common = {k: data[k] for k in ("camera", "camera_sn", "pixel_format", "black_level", "gain_db", "exposure_ms") if k in data}
        for exp in data.get("exposures", []):
            exp_common = {**common, "exp_ms": exp.get("exp_ms")}
            for tk in ("temp_sensor_c", "temp_mainboard_c"):
                if tk in exp and exp[tk] is not None:
                    exp_common[tk] = exp[tk]
            for frame in exp.get("frames", []):
                if isinstance(frame, dict) and frame.get("file"):
                    result[norm_rel(frame["file"])] = _metadata({**exp_common, **frame}, name)
        for station in data.get("stations", []):
            key = station.get("dir") or station.get("station") or station["tag"]
            result[key] = _metadata({**common, **station}, name)
            for step in station.get("lf_steps", []):
                result[key + "/" + step["dir"]] = _metadata(
                    {**common, "camera_sn": station.get("camera_sn", common.get("camera_sn")), **step}, name
                )

    white_meta = source / "white_paired" / "white_meta.json"
    if white_meta.is_file():
        data = json.loads(white_meta.read_bytes())
        if isinstance(data, dict):
            result["white_paired"] = _metadata(data, "white_meta.json")

    manifest_jsonl = source / "manifest.jsonl"
    if manifest_jsonl.is_file():
        for lineno, line in enumerate(manifest_jsonl.read_text(encoding="utf-8-sig").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid capture provenance at {manifest_jsonl}:{lineno}") from exc
            if isinstance(obj, dict) and isinstance(obj.get("file"), str) and obj["file"].strip():
                result[norm_rel(obj["file"])] = _metadata(obj, "manifest.jsonl")

    session_state = source / "session_state.json"
    if session_state.is_file():
        data = json.loads(session_state.read_bytes())
        if isinstance(data, dict):
            meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
            common = {
                k: v
                for k, v in (
                    ("camera_sn", meta.get("sn")),
                    ("black_level", meta.get("black_level")),
                    ("gain_db", meta.get("gain_db")),
                    ("zoom_step", data.get("z200_step")),
                )
                if v is not None
            }
            cards = data.get("cards") if isinstance(data.get("cards"), dict) else {}
            for card_name, card_obj in cards.items():
                if not isinstance(card_obj, dict):
                    continue
                card_common = {**common}
                if card_obj.get("exposure_ms") is not None:
                    card_common["exposure_ms"] = card_obj["exposure_ms"]
                for st in card_obj.get("stations", []):
                    if isinstance(st, dict) and isinstance(st.get("dir"), str):
                        result[f"{card_name}/{st['dir']}"] = _metadata({**card_common, **st}, "session_state.json")

    return result


def _session_provenance(
    source: Path,
) -> tuple[list[tuple[str, datetime, datetime, str]], list[tuple[str, datetime, str]]]:
    """Return ``(closed_windows, open_starts)`` extracted from JSON batch logs.

    Each closed window is ``(rel_prefix, start_utc, end_utc, source_desc)`` where
    both endpoints are recorded in JSON (``session_start..session_end``,
    ``start+duration_sec``, or ``captured_local-max(elapsed_s)``). Each open
    start is ``(rel_prefix, start_utc, source_desc)`` when only a start time is
    recorded.
    """
    closed: list[tuple[str, datetime, datetime, str]] = []
    opens: list[tuple[str, datetime, str]] = []

    def _add_start_end(rel_json: str, prefix: str) -> None:
        path = source / rel_json
        if not path.is_file():
            return
        data = json.loads(path.read_bytes())
        if not isinstance(data, dict):
            return
        s_dt = _parse_p16_dt(data.get("session_start"))
        e_dt = _parse_p16_dt(data.get("session_end"))
        dur = data.get("duration_sec")
        if s_dt is not None and e_dt is not None and e_dt >= s_dt:
            closed.append((prefix, s_dt, e_dt, f"{rel_json}:session_start..session_end"))
        elif s_dt is not None and isinstance(dur, (int, float)) and dur >= 0:
            closed.append((prefix, s_dt, s_dt + timedelta(seconds=float(dur)), f"{rel_json}:session_start+duration_sec"))
        elif s_dt is not None:
            opens.append((prefix, s_dt, f"{rel_json}:session_start"))
        elif isinstance(data.get("session"), str) and isinstance(dur, (int, float)) and dur >= 0:
            s_from_name = _parse_p16_dt(data["session"])
            if s_from_name is not None:
                closed.append((prefix, s_from_name, s_from_name + timedelta(seconds=float(dur)), f"{rel_json}:session+duration_sec"))

    _add_start_end("dark_summary.json", "")
    _add_start_end("scan_summary.json", "")
    _add_start_end("white_matrix_summary.json", "")
    _add_start_end("focus_sweep/white_focus_summary.json", "focus_sweep")
    _add_start_end("zoom_sweep/white_zoom_summary.json", "zoom_sweep")
    _add_start_end("study_ab_meta.json", "")

    session_state = source / "session_state.json"
    if session_state.is_file():
        data = json.loads(session_state.read_bytes())
        cards = data.get("cards") if isinstance(data, dict) and isinstance(data.get("cards"), dict) else {}
        for card_name, card_obj in cards.items():
            if not isinstance(card_obj, dict):
                continue
            end_dt = _parse_p16_dt(card_obj.get("captured_local"))
            stations = card_obj.get("stations") if isinstance(card_obj.get("stations"), list) else []
            elapsed_vals = [float(st["elapsed_s"]) for st in stations if isinstance(st, dict) and isinstance(st.get("elapsed_s"), (int, float)) and st["elapsed_s"] >= 0]
            if end_dt is not None and elapsed_vals:
                max_el = max(elapsed_vals)
                closed.append((
                    card_name,
                    end_dt - timedelta(seconds=max_el),
                    end_dt,
                    f"session_state.json:cards.{card_name}.captured_local-elapsed_s",
                ))

    closed.sort(key=lambda item: len(item[0]), reverse=True)
    opens.sort(key=lambda item: len(item[0]), reverse=True)
    return closed, opens


def _prefix_matches(rel_path: str, prefix: str) -> bool:
    if not prefix:
        return True
    return rel_path == prefix or rel_path.startswith(prefix + "/")


def _infer_hints_from_path(rel_inside: str, default_role: str) -> dict[str, Any]:
    parts_lower = [p.lower() for p in rel_inside.split("/")]
    role = default_role
    if any(p == "dark" or p.startswith("dark_") for p in parts_lower):
        role = "dark"
    elif any(p == "white" or p.startswith("white_") or p == "white_paired" for p in parts_lower):
        role = "white"
    elif any("anchor" in p for p in parts_lower):
        role = "anchor"
    elif any("bringup" in p or "probe" in p for p in parts_lower):
        role = "bringup"

    out: dict[str, Any] = {"role": role}
    mz = _ZOOM_RE.search(rel_inside)
    if mz:
        out["zoom_pos"] = int(mz.group(1))
    mf = _FOCUS_RE.search(rel_inside)
    if mf:
        out["focus_pos"] = int(mf.group(1))
    me = _EXP_MS_RE.search(rel_inside)
    if me:
        out["exp_ms"] = float(int(me.group(1)))
    ma = _APERTURE_RE.search(rel_inside)
    if ma:
        out["aperture"] = ma.group(1)
    if "fbayerrg8" in rel_inside.lower():
        out["pixel_format"] = "BayerRG8"
    elif "fmono12" in rel_inside.lower():
        out["pixel_format"] = "Mono12"
    elif "fmono8" in rel_inside.lower():
        out["pixel_format"] = "Mono8"
    return out


def _is_analysis_file_in_raw_source(source: P16SourceSpec, rel_inside: str, fp: Path) -> tuple[bool, str | None]:
    """Return ``(is_analysis, custom_analysis_rel)`` for a file inside a raw_and_analysis source."""
    parts = rel_inside.split("/")
    parts_lower = [p.lower() for p in parts]
    name = parts[-1]
    name_lower = name.lower()
    ext = fp.suffix.lower()

    # 1. Shared B1 refs hoisted to analysis/refs/
    if source.rel_path in ("20261201/b1_9x9_4f_campaign", "20261201/_4f_bringup") and name in _B1_SHARED_REF_BASENAMES:
        return True, f"analysis/refs/{name}"

    # 2. Any masters/ directory (derived averages, hot-pixel maps, u16 master previews) -> analysis/
    if "masters" in parts_lower:
        return True, f"analysis/{source.bucket}/{rel_inside}"

    # 3. Any directory named logs, thumbs, or non-raw root analysis files
    if parts_lower[0] in ("logs", "thumbs"):
        return True, f"analysis/{source.bucket}/{rel_inside}"

    # 4. Python scripts, logs, csv, md, pdf, or explicit batch summary/manifest files
    if ext in (".py", ".pyc", ".log", ".csv", ".md", ".pdf", ".ps1", ".txt", ".jsonl"):
        # Station-level capture_note.txt inside ST01/ or turb_*/ goes to analysis/<bucket>/... so it doesn't clutter raw/
        return True, f"analysis/{source.bucket}/{rel_inside}"

    if name_lower in BATCH_ANALYSIS_NAMES:
        return True, f"analysis/{source.bucket}/{rel_inside}"

    # Derived summary/QA files at source root (len(parts) == 1) that are not raw images
    if len(parts) == 1 and ext not in RAW_IMAGE_EXTS and not (ext == ".npz" and name_lower.startswith("lidar")):
        # Exception: _4f_bringup/*.jpg are bringup captures!
        if source.default_role == "bringup" and ext in (".jpg", ".jpeg", ".png") and name_lower.startswith(("chk_", "clean_", "probe_")) and not any(
            token in name_lower for token in ("sheet", "overlay", "motor_check")
        ):
            return False, None
        return True, f"analysis/{source.bucket}/{rel_inside}"

    # Derived summary/QA files at intermediate subdir level (e.g. white/focus_sweep/white_focus_summary.json,
    # checkerboard_fixed_study/study_ab_meta.json, calib_*.json)
    if ext == ".json" and any(k in name_lower for k in ("summary", "calib_", "audit", "report", "horiz_fov", "landmarks", "mla_microimage", "study_")):
        return True, f"analysis/{source.bucket}/{rel_inside}"
    if ext == ".npy" or parts_lower[0] in ("astra_view_tensors", "full_9x9_benchmark"):
        return True, f"analysis/{source.bucket}/{rel_inside}"
    if ext in (".jpg", ".png", ".jpeg") and not name_lower.startswith("lidar_rgb") and source.default_role != "bringup":
        return True, f"analysis/{source.bucket}/{rel_inside}"

    return False, None


# ---------------------------------------------------------------------------
# Plan construction: Workstation (W1, W2) and P16Gen2 (P0..P4)
# ---------------------------------------------------------------------------

def build_workstation_plan(root: Path, batches: Sequence[str]) -> dict[str, Any]:
    root = Path(os.path.abspath(root))
    batch_set = {b.upper() for b in batches}
    moves: list[dict[str, Any]] = []
    notes_merges: list[dict[str, Any]] = []
    root_note_copies: list[dict[str, Any]] = []
    conflicts: list[str] = []
    seen_dst: dict[str, str] = {}
    source_dirs: list[str] = []
    total_src_bytes = 0
    total_src_files = 0

    for wm in WORKSTATION_MAPPINGS:
        if wm.batch not in batch_set:
            continue
        target_dir = root / wm.target_topic
        if target_dir.exists():
            conflicts.append(f"Target topic already exists: {wm.target_topic}")
        note_sources: list[dict[str, str]] = []

        for src_rel, prefix in wm.sources:
            src_dir = root / src_rel
            if not src_dir.exists():
                conflicts.append(f"Missing workstation source: {src_rel}")
                continue
            source_dirs.append(src_rel)
            files = _iter_regular_files(src_dir)
            for fp in files:
                rel_inside = norm_rel(fp.relative_to(src_dir))
                sz = fp.stat().st_size
                total_src_bytes += sz
                total_src_files += 1
                if rel_inside.lower() == "capture_note.txt":
                    note_sources.append({"src_rel": norm_rel(fp.relative_to(root)), "label": prefix.rstrip("_") or src_dir.name})
                # Prefix top-level basename inside analysis/
                parts = rel_inside.split("/")
                if prefix:
                    parts[-1] = prefix + parts[-1]
                dst_rel = norm_rel(Path(wm.target_topic) / "analysis" / Path(*parts))
                if wm.keep_root_capture_note_from and norm_rel(fp.relative_to(root)) == norm_rel(wm.keep_root_capture_note_from):
                    # Move original capture_note.txt directly to <target>/capture_note.txt
                    dst_rel = norm_rel(Path(wm.target_topic) / "capture_note.txt")
                dst_key = dst_rel.casefold()
                if dst_key in seen_dst:
                    conflicts.append(f"Workstation destination collision: {dst_rel} <- {seen_dst[dst_key]} & {norm_rel(fp.relative_to(root))}")
                seen_dst[dst_key] = norm_rel(fp.relative_to(root))
                if len(str(root / dst_rel)) >= WINDOWS_PATH_LIMIT:
                    conflicts.append(f"Path exceeds {WINDOWS_PATH_LIMIT} chars: {root / dst_rel}")
                moves.append({
                    "batch": wm.batch,
                    "target_topic": wm.target_topic,
                    "kind": "analysis",
                    "src_rel": norm_rel(fp.relative_to(root)),
                    "dst_rel": dst_rel,
                    "size_bytes": sz,
                    "mtime_ns": fp.stat().st_mtime_ns,
                })
        if note_sources:
            notes_merges.append({
                "target_topic": wm.target_topic,
                "notes_rel": norm_rel(Path(wm.target_topic) / "notes.md"),
                "sources": note_sources,
            })

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "workstation",
        "root": str(root),
        "batches": sorted(batch_set),
        "generated_at_utc": format_utc(utc_now()),
        "source_dirs": source_dirs,
        "moves": moves,
        "notes_merges": notes_merges,
        "root_note_copies": root_note_copies,
        "captures_by_topic": {},
        "events_by_topic": {},
        "invalidations_by_topic": {},
        "empty_dirs_to_remove": [],
        "tar_staging_plan": [],
        "frozen_calib_rewrites": [],
        "summary": {
            "source_dirs": len(source_dirs),
            "total_files": total_src_files,
            "total_bytes": total_src_bytes,
            "planned_moves": len(moves),
            "conflicts": len(conflicts),
        },
        "conflicts": conflicts,
    }


def verify_tar_parity(tar_path: Path, unpacked_dir: Path, *, check_sha256: bool) -> dict[str, Any]:
    """Verify every regular member in ``tar_path`` matches ``unpacked_dir``.

    Supports both flat archive paths and archives wrapped in a single leading
    folder matching ``unpacked_dir.name`` (or its ``_slim`` base name).
    """
    if not tar_path.is_file():
        return {"ok": False, "reason": f"Missing tar: {tar_path}", "checked": 0}
    if not unpacked_dir.is_dir():
        return {"ok": False, "reason": f"Missing unpacked dir: {unpacked_dir}", "checked": 0}
    checked = 0
    try:
        _checked(tar_path)
        _checked(unpacked_dir)
        with tarfile.open(tar_path, "r") as tf:
            disk_files = {p.relative_to(unpacked_dir).as_posix() for p in _iter_regular_files(unpacked_dir)}
            members = []
            archive_dirs = set()
            for member in tf:
                name = member.name.removeprefix("./").rstrip("/") if member.isdir() else member.name.removeprefix("./")
                if member.isdir() and name in (".", "") and member.name in (".", "./"):
                    continue
                _safe_rel(name)
                if member.isfile():
                    members.append(member)
                elif member.isdir():
                    archive_dirs.add(name)
                else:
                    raise ValueError(f"Unsupported tar member type: {member.name!r}")
            if not members:
                return {"ok": False, "reason": "Tar archive contains zero regular files", "checked": 0}
            allowed_prefixes = {
                unpacked_dir.name,
                unpacked_dir.name[:-5] if unpacked_dir.name.endswith("_slim") else unpacked_dir.name,
            }
            norm_names = []
            for member in members:
                rel = norm_rel(member.name)
                if rel.startswith("./"):
                    rel = rel[2:]
                if not rel or ".." in rel.split("/"):
                    return {"ok": False, "reason": f"Unsafe member path {member.name!r}", "checked": checked}
                norm_names.append(rel)

            # Strip single leading wrapper prefix only if ALL members share the same allowed prefix
            # and direct path does not exist under unpacked_dir.
            first_segs = {n.split("/", 1)[0] for n in norm_names if "/" in n}
            strip_prefix = ""
            if len(first_segs) == 1 and all("/" in n for n in norm_names):
                cand_prefix = next(iter(first_segs))
                if cand_prefix in allowed_prefixes and not (unpacked_dir / cand_prefix).exists():
                    strip_prefix = cand_prefix + "/"

            for member, rel in zip(members, norm_names):
                rel_unp = rel[len(strip_prefix):] if strip_prefix else rel
                sib = unpacked_dir / Path(*rel_unp.split("/"))
                if rel_unp not in disk_files:
                    return {"ok": False, "reason": f"Unpacked member missing: {rel_unp}", "checked": checked}
                disk_files.remove(rel_unp)
                if sib.stat().st_size != member.size:
                    return {"ok": False, "reason": f"Size mismatch for {rel_unp}: tar={member.size} disk={sib.stat().st_size}", "checked": checked}
                if check_sha256:
                    ef = tf.extractfile(member)
                    if ef is None:
                        return {"ok": False, "reason": f"Cannot extract {rel}", "checked": checked}
                    with ef:
                        h_tar = _sha256_stream(ef)
                    h_disk = _sha256_file(sib)
                    if h_tar != h_disk:
                        return {"ok": False, "reason": f"SHA-256 mismatch for {rel_unp}", "checked": checked}
                checked += 1
            if disk_files:
                raise ValueError(f"Extra unpacked file: {min(disk_files)}")
            expected_dirs = {parent.as_posix() for rel in norm_names for parent in
                             Path(rel.removeprefix(strip_prefix)).parents if parent != Path(".")}
            expected_dirs.update(name.removeprefix(strip_prefix) for name in archive_dirs if name != strip_prefix.rstrip("/"))
            disk_dirs = {d.relative_to(unpacked_dir).as_posix() for d in unpacked_dir.rglob("*") if d.is_dir()}
            if expected_dirs != disk_dirs:
                raise ValueError(f"Unpacked directory mismatch: {min(expected_dirs ^ disk_dirs)}")
    except (tarfile.TarError, OSError, ValueError, RuntimeError) as exc:
        return {"ok": False, "reason": f"Tar read error: {exc}", "checked": checked}
    mode_lbl = "SHA-256" if check_sha256 else "size"
    return {"ok": True, "reason": f"{mode_lbl} parity {checked}/{checked} verified", "checked": checked}


def _plan_p16_topic(root: Path, mapping: P16TopicMapping, seen_dst: dict[str, str], conflicts: list[str]) -> dict[str, Any]:
    target_dir = root / mapping.target_topic
    if target_dir.exists():
        conflicts.append(f"Target topic already exists: {mapping.target_topic}")

    moves: list[dict[str, Any]] = []
    captures: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    invalidations: list[dict[str, Any]] = []
    note_sources: list[dict[str, str]] = []
    source_paths: list[str] = []
    frozen_rewrites: list[dict[str, Any]] = []

    seq = 0
    total_bytes = 0
    total_files = 0

    def register_move(src_fp: Path, dst_rel: str, kind: str) -> int:
        nonlocal total_bytes, total_files
        src_rel = norm_rel(src_fp.relative_to(root))
        sz = src_fp.stat().st_size
        total_bytes += sz
        total_files += 1
        dk = dst_rel.casefold()
        if dk in seen_dst:
            conflicts.append(f"Destination collision: {dst_rel} <- {seen_dst[dk]} & {src_rel}")
        seen_dst[dk] = src_rel
        if len(str(root / dst_rel)) >= WINDOWS_PATH_LIMIT:
            conflicts.append(f"Path exceeds {WINDOWS_PATH_LIMIT} chars: {root / dst_rel}")
        moves.append({
            "batch": mapping.batch,
            "target_topic": mapping.target_topic,
            "kind": kind,
            "src_rel": src_rel,
            "dst_rel": dst_rel,
            "size_bytes": sz,
            "mtime_ns": src_fp.stat().st_mtime_ns,
        })
        return sz

    for src_spec in mapping.sources:
        src_path = root / src_spec.rel_path
        if not src_path.exists():
            conflicts.append(f"Missing P16Gen2 source: {src_spec.rel_path}")
            continue
        source_paths.append(src_spec.rel_path)

        if src_spec.kind == "single_file_analysis":
            if not src_path.is_file():
                conflicts.append(f"Expected single file: {src_spec.rel_path}")
                continue
            dst_rel = norm_rel(Path(mapping.target_topic) / "analysis" / src_spec.bucket / src_path.name)
            register_move(src_path, dst_rel, "analysis")
            continue

        if src_spec.kind == "analysis_only":
            for fp in _iter_regular_files(src_path):
                rel_in = norm_rel(fp.relative_to(src_path))
                if rel_in.lower() == "capture_note.txt":
                    note_sources.append({"src_rel": norm_rel(fp.relative_to(root)), "label": src_spec.bucket})
                dst_rel = norm_rel(Path(mapping.target_topic) / "analysis" / src_spec.bucket / rel_in)
                register_move(fp, dst_rel, "analysis")
            continue

        if src_spec.kind == "cache_only":
            for fp in _iter_regular_files(src_path):
                rel_in = norm_rel(fp.relative_to(src_path))
                dst_rel = norm_rel(Path(mapping.target_topic) / "cache" / src_spec.bucket / rel_in)
                register_move(fp, dst_rel, "cache")
            continue

        # --- raw_and_analysis ---
        all_files = _iter_regular_files(src_path)
        summary_meta = _summary_metadata(src_path)
        closed_windows, open_starts = _session_provenance(src_path)

        # Check for log-only undone/relocated station records in session_manifest.jsonl
        sm_path = src_path / "session_manifest.jsonl"
        if sm_path.is_file():
            existing_top_dirs = {c.name for c in src_path.iterdir() if c.is_dir()}
            missing_stations: list[str] = []
            first_ev_dt: datetime | None = None
            for line in sm_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                st_name = obj.get("station")
                if isinstance(st_name, str) and st_name and st_name not in existing_top_dirs:
                    missing_stations.append(st_name)
                    if first_ev_dt is None:
                        ts_info = _extract_time_from_name(st_name)
                        first_ev_dt = ts_info[0] if ts_info else datetime.fromtimestamp(sm_path.stat().st_mtime, tz=timezone.utc)
            if missing_stations:
                assert first_ev_dt is not None
                preview = ", ".join(missing_stations[:5])
                more = f" (+{len(missing_stations) - 5} more; see analysis/{src_spec.bucket}/session_manifest.jsonl)" if len(missing_stations) > 5 else ""
                events.append({
                    "event_kind": "note",
                    "recorded_at_utc": format_utc(first_ev_dt),
                    "camera_sn": src_spec.camera_sn,
                    "detail": (
                        f"Legacy session_manifest.jsonl lists {len(missing_stations)} station(s) with no directory on disk "
                        f"in {src_spec.rel_path}: {preview}{more}"
                    ),
                })

        # Partition files into analysis vs raw-grouped-by-parent-dir
        raw_by_parent: dict[str, list[tuple[Path, str]]] = {}
        for fp in all_files:
            rel_in = norm_rel(fp.relative_to(src_path))
            if rel_in.lower().endswith("capture_note.txt"):
                note_sources.append({"src_rel": norm_rel(fp.relative_to(root)), "label": f"{src_spec.bucket}/{rel_in}"})
            is_ana, ana_rel = _is_analysis_file_in_raw_source(src_spec, rel_in, fp)
            if is_ana:
                assert ana_rel is not None
                dst_rel = norm_rel(Path(mapping.target_topic) / ana_rel)
                register_move(fp, dst_rel, "analysis")
                if fp.name == "calib_9x9_b1_frozen.json" and mapping.target_topic == "20261201_m9_4f_100m_b1":
                    frozen_rewrites.append({
                        "target_topic": mapping.target_topic,
                        "calib_dst_rel": dst_rel,
                        "backup_rel": norm_rel(Path(mapping.target_topic) / "analysis" / src_spec.bucket / "calib_9x9_b1_frozen.legacy_paths.json"),
                        "updates": {
                            "centers_path": r"D:\20261201_m9_4f_100m_b1\analysis\refs\mla_centers_refined.npy",
                            "dark_path": r"D:\20261201_m9_dark_pla_cap\analysis\bare\masters",
                            "white_path": r"D:\20261201_m9_4f_100m_b1\analysis\refs\white_net_f32.npy",
                        },
                    })
            else:
                par_rel = norm_rel(fp.parent.relative_to(src_path))
                raw_by_parent.setdefault(par_rel, []).append((fp, rel_in))

        # Track the position-level LiDAR once for all subordinate focus bursts.
        parent_capture_ids: dict[str, str] = {}

        # Process parents shallowest-first so outer pos_01 is allocated before pos_01/s001_...
        sorted_parents = sorted(raw_by_parent.keys(), key=lambda k: (0 if k == "." else len(k.split("/")), k))
        for par_rel in sorted_parents:
            group = sorted(raw_by_parent[par_rel], key=lambda item: item[1])
            # Determine if this folder holds loose individual raw frames (each file = 1 capture)
            # vs a multi-file atomic station/step folder (all files in folder = 1 capture).
            exts = {fp.suffix.lower() for fp, _ in group}
            all_raw_imgs = all(fp.suffix.lower() in RAW_IMAGE_EXTS for fp, _ in group)
            is_loose_frames = (
                par_rel == "."
                or (all_raw_imgs and any(fp.name.startswith("Pic_") for fp, _ in group))
                or (all_raw_imgs and len(group) >= 8 and any(p.startswith("exp_") or p in ("raw_tif", "checker", "dark", "white", "F1.4", "F2", "F2.8", "F4", "F5.6", "F8", "F16", "repeatability_200mm", "focus_sweep_200mm", "zoom_sweep_9stops") for p in par_rel.split("/")))
                or (src_spec.default_role == "bringup" and par_rel == ".")
            )

            units: list[list[tuple[Path, str]]] = [[item] for item in group] if is_loose_frames else [group]
            for unit in units:
                # Inspect JSON metadata inside this unit if present
                meta_parsed: dict[str, Any] = {}
                for fp, _ in unit:
                    if fp.suffix.lower() == ".json":
                        parsed = _extract_meta_from_json(fp)
                        if parsed:
                            meta_parsed.update(parsed)
                            break

                rep_rel = unit[0][1] if len(unit) == 1 else par_rel
                meta_parsed = {**summary_meta.get(par_rel, {}), **summary_meta.get(rep_rel, {}), **meta_parsed}
                hints = _infer_hints_from_path(rep_rel, src_spec.default_role)
                role = hints["role"]
                if "_trash_occluded" in par_rel.lower():
                    role = "data"

                # Resolve camera identity
                cam_sn = meta_parsed.get("camera_sn") or src_spec.camera_sn
                if src_spec.camera_sn and cam_sn != src_spec.camera_sn:
                    conflicts.append(f"Camera SN mismatch in {src_path}/{rep_rel}: {cam_sn} vs {src_spec.camera_sn}")
                sn_res, cam_tag = resolve_camera_identity(camera_sn=cam_sn)

                # Resolve timestamp factually: JSON > filename/folder > closed-window mtime > provisional mtime
                time_extra: dict[str, Any] = {}
                if "dt" in meta_parsed:
                    cap_dt = meta_parsed["dt"]
                    time_source = meta_parsed["time_source"]
                else:
                    ts_hit = _extract_time_from_name(unit[0][0].name) or _extract_time_from_name(Path(par_rel).name)
                    if ts_hit is not None:
                        cap_dt, time_source = ts_hit
                    else:
                        cap_dt = datetime.fromtimestamp(min(fp.stat().st_mtime for fp, _ in unit), tz=timezone.utc)
                        matched_win = None
                        for prefix, w_start, w_end, w_src in closed_windows:
                            if _prefix_matches(rep_rel, prefix) or _prefix_matches(par_rel, prefix):
                                if w_start - timedelta(seconds=10) <= cap_dt <= w_end + timedelta(seconds=60):
                                    matched_win = (w_start, w_end, w_src)
                                    break
                        if matched_win is not None:
                            w_start, w_end, w_src = matched_win
                            time_source = "file_mtime_in_session_window"
                            time_extra["session_window_utc"] = [format_utc(w_start), format_utc(w_end)]
                            time_extra["session_window_source"] = w_src
                        else:
                            time_source = "file_mtime_utc"
                            time_extra["time_uncertain"] = True
                            for prefix, s_dt, s_src in open_starts:
                                if _prefix_matches(rep_rel, prefix) or _prefix_matches(par_rel, prefix):
                                    if cap_dt >= s_dt - timedelta(seconds=10):
                                        time_extra["session_start_utc"] = format_utc(s_dt)
                                        time_extra["session_start_source"] = s_src
                                        break

                seq += 1
                compact_utc = cap_dt.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                capture_id = f"{compact_utc}_{seq:04d}_{role}_{cam_tag}"

                raw_files: list[str] = []
                legacy_files_map: dict[str, dict[str, Any]] = {}
                used_parts: set[str] = set()
                for idx_f, (fp, rel_in) in enumerate(unit):
                    part = _slug(fp.stem, max_len=36)
                    if part.casefold() in used_parts:
                        part = f"{part}_{idx_f:02d}"
                    used_parts.add(part.casefold())
                    ext = fp.suffix.lower()
                    new_name = f"{capture_id}_{part}{ext}"
                    dst_rel = norm_rel(Path(mapping.target_topic) / "raw" / new_name)
                    sz = register_move(fp, dst_rel, "raw")
                    raw_files.append(new_name)
                    legacy_files_map[new_name] = {
                        "legacy_source": src_spec.rel_path,
                        "legacy_rel_path": rel_in,
                        "size_bytes": sz,
                    }

                # Build tag combining source tag_prefix and folder label
                tag_parts = [p for p in (src_spec.tag_prefix, "" if par_rel == "." else _slug(par_rel, max_len=40)) if p]
                tag_val = "/".join(tag_parts) if tag_parts else None

                extra: dict[str, Any] = {
                    "time_source": time_source,
                    "legacy_source": src_spec.rel_path,
                    "legacy_bucket": src_spec.bucket,
                    "legacy_files": legacy_files_map,
                    **time_extra,
                }
                if len(unit) == 1:
                    extra["legacy_rel_path"] = unit[0][1]
                # Link inner focus steps to outer pos LiDAR capture if outer parent already had a capture
                if "/" in par_rel:
                    outer_par = par_rel.rsplit("/", 1)[0]
                    if outer_par in parent_capture_ids:
                        extra["outer_pos"] = outer_par
                        extra["outer_pos_capture_id"] = parent_capture_ids[outer_par]
                if not is_loose_frames and any(fp.name.lower() == "lidar_points.npz" for fp, _ in unit):
                    parent_capture_ids[par_rel] = capture_id

                cap_rec = {
                    "capture_id": capture_id,
                    "seq": seq,
                    "captured_at_utc": format_utc(cap_dt),
                    "role": role,
                    "files": raw_files,
                    "camera_sn": sn_res,
                    "camera_tag": cam_tag,
                    "lens": src_spec.lens,
                    "exp_ms": meta_parsed.get("exp_ms", hints.get("exp_ms")),
                    "gain_db": meta_parsed.get("gain_db"),
                    "black_level": meta_parsed.get("black_level"),
                    "pixel_format": meta_parsed.get("pixel_format", hints.get("pixel_format")),
                    "temp_sensor_c": meta_parsed.get("temp_sensor_c"),
                    "temp_mainboard_c": meta_parsed.get("temp_mainboard_c"),
                    "zoom_pos": meta_parsed.get("zoom_pos", hints.get("zoom_pos")),
                    "focus_pos": meta_parsed.get("focus_pos", hints.get("focus_pos")),
                    "aperture": hints.get("aperture"),
                    "tag": tag_val,
                    "note": meta_parsed.get("note"),
                    "extra": extra,
                }
                captures.append(cap_rec)

                if "_trash_occluded" in par_rel.lower():
                    invalidations.append({
                        "target_capture_id": capture_id,
                        "reason": f"legacy _trash_occluded ({src_spec.rel_path}/{par_rel})",
                        "recorded_at_utc": format_utc(cap_dt),
                    })

    return {
        "target_topic": mapping.target_topic,
        "batch": mapping.batch,
        "source_paths": source_paths,
        "moves": moves,
        "captures": captures,
        "events": events,
        "invalidations": invalidations,
        "note_sources": note_sources,
        "frozen_rewrites": frozen_rewrites,
        "total_files": total_files,
        "total_bytes": total_bytes,
    }


def build_p16_plan(
    root: Path,
    batches: Sequence[str],
    *,
    check_tar_sha256: bool = False,
    allow_provisional_mtime: bool = False,
) -> dict[str, Any]:
    root = Path(os.path.abspath(root))
    batch_set = {b.upper() for b in batches}
    moves: list[dict[str, Any]] = []
    captures_by_topic: dict[str, list[dict[str, Any]]] = {}
    events_by_topic: dict[str, list[dict[str, Any]]] = {}
    invalidations_by_topic: dict[str, list[dict[str, Any]]] = {}
    notes_merges: list[dict[str, Any]] = []
    frozen_calib_rewrites: list[dict[str, Any]] = []
    empty_dirs_to_remove: list[str] = []
    tar_staging_plan: list[dict[str, Any]] = []
    source_dirs: list[str] = []
    conflicts: list[str] = []
    warnings: list[str] = []
    seen_dst: dict[str, str] = {}
    total_files = 0
    total_bytes = 0
    provisional_mtime_count = 0

    if "P0" in batch_set:
        for rel in P16_EMPTY_DIRS_P0:
            p = _checked(root / rel)
            if not p.exists():
                conflicts.append(f"Missing P0 directory: {rel}")
                continue
            if is_reparse_point(p) or not p.is_dir():
                conflicts.append(f"P0 target is not a normal directory: {rel}")
                continue
            entries = list(os.scandir(p))
            if entries:
                conflicts.append(f"P0 target is NOT empty ({len(entries)} entries): {rel}")
                continue
            empty_dirs_to_remove.append(rel)

        for tar_rel, unpacked_rel in P16_TAR_CARVE_OUTS_P0:
            tp = root / tar_rel
            up = root / unpacked_rel
            if not tp.exists():
                conflicts.append(f"Missing P0 tar: {tar_rel}")
                continue
            ver = verify_tar_parity(tp, up, check_sha256=check_tar_sha256)
            if ver["ok"]:
                tar_staging_plan.append({
                    "tar_rel": tar_rel,
                    "unpacked_rel": unpacked_rel,
                    "size_bytes": tp.stat().st_size,
                    "detail": ver["reason"],
                })
            else:
                conflicts.append(f"P0 tar parity failed for {tar_rel}: {ver['reason']}")

    for mapping in P16_TOPIC_MAPPINGS:
        if mapping.batch not in batch_set:
            continue
        res = _plan_p16_topic(root, mapping, seen_dst, conflicts)
        unresolved = [c for c in res["captures"] if c["extra"]["time_source"] == "file_mtime_utc"]
        if unresolved:
            provisional_mtime_count += len(unresolved)
            msg = f"{mapping.target_topic}: {len(unresolved)} provisional capture time(s) from filesystem mtime only"
            if allow_provisional_mtime:
                warnings.append(msg)
            else:
                conflicts.append(msg)
        source_dirs.extend(res["source_paths"])
        moves.extend(res["moves"])
        total_files += res["total_files"]
        total_bytes += res["total_bytes"]
        if res["captures"]:
            captures_by_topic[mapping.target_topic] = res["captures"]
        if res["events"]:
            events_by_topic[mapping.target_topic] = res["events"]
        if res["invalidations"]:
            invalidations_by_topic[mapping.target_topic] = res["invalidations"]
        if res["note_sources"]:
            notes_merges.append({
                "target_topic": mapping.target_topic,
                "notes_rel": norm_rel(Path(mapping.target_topic) / "notes.md"),
                "sources": res["note_sources"],
            })
        frozen_calib_rewrites.extend(res["frozen_rewrites"])

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "p16gen2",
        "root": str(root),
        "batches": sorted(batch_set),
        "generated_at_utc": format_utc(utc_now()),
        "source_dirs": source_dirs,
        "moves": moves,
        "notes_merges": notes_merges,
        "captures_by_topic": captures_by_topic,
        "events_by_topic": events_by_topic,
        "invalidations_by_topic": invalidations_by_topic,
        "empty_dirs_to_remove": empty_dirs_to_remove,
        "tar_staging_plan": tar_staging_plan,
        "frozen_calib_rewrites": frozen_calib_rewrites,
        "summary": {
            "source_entries": len(source_dirs),
            "total_files": total_files,
            "total_bytes": total_bytes,
            "planned_moves": len(moves),
            "capture_records": sum(len(v) for v in captures_by_topic.values()),
            "event_records": sum(len(v) for v in events_by_topic.values()),
            "invalidation_records": sum(len(v) for v in invalidations_by_topic.values()),
            "p0_empty_dirs": len(empty_dirs_to_remove),
            "p0_staged_tars": len(tar_staging_plan),
            "p0_staged_tar_bytes": sum(t["size_bytes"] for t in tar_staging_plan),
            "provisional_mtime_captures": provisional_mtime_count,
            "provisional_mtime_allowed": bool(allow_provisional_mtime),
            "conflicts": len(conflicts),
            "warnings": len(warnings),
        },
        "warnings": warnings,
        "conflicts": conflicts,
    }


# ---------------------------------------------------------------------------
# Apply & Rollback (strict same-volume os.replace + WAL MIGRATION_MAP.json)
# ---------------------------------------------------------------------------

def _maintenance():
    try:
        from scripts.maintenance import reorganize_local_data
    except ModuleNotFoundError:
        import reorganize_local_data  # alongside this script in a flat deployment
    return reorganize_local_data


def _fingerprint(path: Path) -> list[int]:
    st = _checked(path).stat()
    if not path.is_file():
        raise ValueError(f"Expected regular file: {path}")
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns]


def _move(src: Path, dst: Path, identity: list[int]) -> None:
    if _fingerprint(src) != identity:
        raise RuntimeError(f"Source changed: {src}")
    _checked(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(dst) or not same_volume(src, dst.parent):
        raise RuntimeError(f"Destination exists or cross-volume move: {dst}")
    if os.name == "nt":
        os.rename(src, dst)  # Windows fails atomically if a destination appeared.
    else:
        os.link(src, dst)  # no-clobber; recovery recognizes the same-inode pair
        src.unlink()


def _prepare_generated(plan: dict, scratch: Path) -> dict[str, bytes]:
    """Exercise the actual store writer on metadata only, before moving any originals."""
    root = Path(plan["root"])
    outputs = {}
    raw_paths = {m["dst_rel"] for m in plan["moves"] if m["kind"] == "raw"}
    referenced = set()
    topics = set(plan["captures_by_topic"]) | set(plan["events_by_topic"]) | set(plan["invalidations_by_topic"])
    for topic in sorted(topics):
        store = CaptureStore(scratch / _safe_rel(topic))
        captures = plan["captures_by_topic"].get(topic, [])
        for c in captures:
            store.append_capture(**{k: v for k, v in c.items() if k != "captured_at_utc"},
                                 captured_at=c["captured_at_utc"], verify_files_exist=False)
            referenced.update(f"{topic}/raw/{f}" for f in c["files"])
        invalid = plan["invalidations_by_topic"].get(topic, [])
        events = plan["events_by_topic"].get(topic, [])
        for inv in invalid:
            store.invalidate(inv["target_capture_id"], inv["reason"], at=inv["recorded_at_utc"])
        for ev in events:
            store.append_event(ev["event_kind"], ev["detail"], at=ev["recorded_at_utc"],
                               camera_sn=ev.get("camera_sn"), mirror_notes=False)
        if len(store.read_records(strict=True)) != len(captures) + len(invalid) + len(events):
            raise ValueError(f"Manifest record count mismatch in {topic}")
        outputs[f"{topic}/raw/captures.jsonl"] = store.manifest_path.read_bytes()
    if raw_paths != referenced:
        raise ValueError("Raw destination set differs from manifest payloads")
    for nm in plan["notes_merges"]:
        blocks = [f"# Experiment Notes: {Path(nm['target_topic']).name}", ""]
        for src in nm["sources"]:
            path = _checked(root / _safe_rel(src["src_rel"]))
            blocks.extend([f"## Legacy Capture Note ({src['src_rel']})", "",
                           path.read_text(encoding="utf-8", errors="replace").strip() or "_(empty)_", ""])
        for ev in plan["events_by_topic"].get(nm["target_topic"], []):
            blocks.append(f"- {ev['recorded_at_utc']} {ev['event_kind']}: {ev['detail']}")
        outputs[nm["notes_rel"]] = ("\n".join(blocks).rstrip() + "\n").encode()
    sources = {m["dst_rel"]: m["src_rel"] for m in plan["moves"]}
    for fr in plan["frozen_calib_rewrites"]:
        dst = fr["calib_dst_rel"]
        obj = json.loads(_checked(root / _safe_rel(sources[dst])).read_bytes())
        obj.update(fr["updates"])
        outputs[dst] = (json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    return outputs


def _publish(path: Path, data: bytes) -> None:
    # This deterministic temporary name is also covered by rollback.
    tmp = _checked(path.with_name(path.name + ".migration-partial"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("xb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.link(tmp, path)  # exclusive atomic publication on NTFS and POSIX
    tmp.unlink()


def apply_plan(plan: dict[str, Any], *, map_path: Path, tar_staging_dir: Path | None = None) -> dict[str, Any]:
    if plan["conflicts"]:
        raise RuntimeError(f"Conflicting plan: {plan['conflicts'][0]}")
    root = _checked(Path(plan["root"]).absolute())
    map_path = _checked(map_path.absolute())
    stage = _checked((tar_staging_dir or root / "_trash_staging/20261202_p16_cache_tars").absolute())
    topics = {_checked(root / _safe_rel(m["target_topic"])) for m in plan["moves"]}
    sources = {_checked(root / _safe_rel(s)) for s in plan["source_dirs"] + plan["empty_dirs_to_remove"]}
    if any(map_path.is_relative_to(p) for p in topics | sources | {stage}):
        raise ValueError("MIGRATION_MAP must be outside source, destination and trash trees")
    if any(os.path.lexists(p) for p in topics) or os.path.lexists(map_path):
        raise FileExistsError("Existing topic or MIGRATION_MAP; refusing overwrite")
    helper = _maintenance()
    map_path.parent.mkdir(parents=True, exist_ok=True)
    with helper._staging_lock(map_path.parent), tempfile.TemporaryDirectory() as tmp:
        if os.path.lexists(map_path):
            raise FileExistsError(map_path)
        outputs = _prepare_generated(plan, Path(tmp))
        backups = {fr["calib_dst_rel"]: fr["backup_rel"] for fr in plan["frozen_calib_rewrites"]}
        moves = []
        dirs_before = set()
        for src in sources:
            if src.is_dir():
                dirs_before.add(src)
                dirs_before.update(p for p in src.rglob("*") if p.is_dir())
        targets = set()
        total = 0
        for m in plan["moves"]:
            src = _checked(root / _safe_rel(m["src_rel"]))
            dst_rel = backups.get(m["dst_rel"], m["dst_rel"])
            dst = _checked(root / _safe_rel(dst_rel))
            sig = _fingerprint(src)
            if sig[2] != m["size_bytes"] or (m.get("mtime_ns") is not None and sig[3] != m["mtime_ns"]):
                raise RuntimeError(f"Source changed since planning: {src}")
            if dst in targets or os.path.lexists(dst):
                raise FileExistsError(dst)
            targets.add(dst)
            total += sig[2]
            moves.append({**m, "dst_rel": dst_rel, "identity": sig})
        if total != plan["summary"]["total_bytes"] or len(moves) != plan["summary"]["planned_moves"]:
            raise ValueError("Move totals differ from plan")
        generated = {}
        for rel, data in outputs.items():
            path = _checked(root / _safe_rel(rel))
            for dest in (path, path.with_name(path.name + ".migration-partial")):
                if dest in targets or os.path.lexists(dest):
                    raise FileExistsError(dest)
                targets.add(dest)
            generated[rel] = hashlib.sha256(data).hexdigest()
        tars = []
        for t in plan["tar_staging_plan"]:
            if stage.exists() or not helper.same_volume(root, stage):
                raise RuntimeError(f"Need unused same-volume trash directory: {stage}")
            tar = root / _safe_rel(t["tar_rel"])
            ver = verify_tar_parity(tar, root / _safe_rel(t["unpacked_rel"]), check_sha256=True)
            if not ver["ok"]:
                raise RuntimeError(ver["reason"])
            tars.append({**t, "detail": ver["reason"], "identity": _fingerprint(tar)})
        for rel in plan["empty_dirs_to_remove"]:
            if any(_checked(root / _safe_rel(rel)).iterdir()):
                raise RuntimeError(f"P0 directory no longer empty: {rel}")
        new_dirs = {p for dest in targets for p in dest.parents if p.is_relative_to(root) and not p.exists()}
        wal = dict(schema_version="2", mode=plan["mode"], root=str(root), batches=plan["batches"],
                   status="in_progress", moves=moves, generated_files=generated,
                   source_dirs=sorted(p.relative_to(root).as_posix() for p in dirs_before),
                   new_dirs=sorted(p.relative_to(root).as_posix() for p in new_dirs),
                   staging_dir=str(stage), staged_tars=tars,
                   provisional_mtime_captures=plan["summary"].get("provisional_mtime_captures", 0),
                   provisional_mtime_allowed=bool(plan["summary"].get("provisional_mtime_allowed", False)),
                   started_at_utc=format_utc(utc_now()))
        _write_json_atomic(map_path, wal)
        for topic in topics:
            topic.mkdir(parents=True, exist_ok=False)
        for m in moves:
            _move(root / m["src_rel"], root / m["dst_rel"], m["identity"])
        for rel, data in outputs.items():
            _publish(root / rel, data)
            if _sha256_file(root / rel) != generated[rel]:
                raise RuntimeError(f"Published metadata hash mismatch: {rel}")
        for m in moves:
            if _fingerprint(root / m["dst_rel"]) != m["identity"]:
                raise RuntimeError(f"Moved file identity mismatch: {m['dst_rel']}")
        if tars:
            stage.mkdir(parents=True, exist_ok=False)
            with helper._staging_lock(stage):
                mf = helper._new_manifest(root, stage)
                now = utc_now()
                for t in tars:
                    src = root / t["tar_rel"]
                    dst = stage / "payload" / t["tar_rel"]
                    item = dict(original_path=str(src), staged_path=str(dst), rel_path=t["tar_rel"],
                                size_bytes=t["size_bytes"], file_count=1, item_type="file",
                                tier="P0_VERIFIED_REDUNDANT_TAR", reason=t["detail"], status="staging_pending",
                                staged_at_utc=format_utc(now), review_after_utc=format_utc(now + timedelta(days=14)))
                    mf["items"].append(item)
                    helper._save_manifest(stage, mf)
                    _move(src, dst, t["identity"])
                    item["status"] = "staged"
                    helper._save_manifest(stage, mf)
        for path in sorted(dirs_before, key=lambda p: len(p.parts), reverse=True):
            _checked(path).rmdir()  # also catches unexpected new files
        wal["status"] = "completed"
        wal["finished_at_utc"] = format_utc(utc_now())
        _write_json_atomic(map_path, wal)
        return wal


def rollback_migration(map_path: Path, *, expected_root: Path | None = None) -> dict[str, Any]:
    map_path = _checked(map_path.absolute())
    helper = _maintenance()
    with helper._staging_lock(map_path.parent):
        wal = json.loads(map_path.read_bytes())
        root = _checked(Path(wal["root"]).absolute())
        if expected_root is not None and root != expected_root.absolute():
            raise ValueError("Migration map root mismatch")
        if wal["schema_version"] != "2":
            raise ValueError("Legacy map lacks a complete recovery journal")
        if wal["status"] == "rolled_back":
            return {"restored_files": 0, "status": "rolled_back"}
        # Resolve every operation against actual disk state before removing anything.
        restore = []
        duplicate_links = []
        for m in reversed(wal["moves"]):
            src = _checked(root / _safe_rel(m["src_rel"]))
            dst = _checked(root / _safe_rel(m["dst_rel"]))
            if src.exists() and dst.exists() and os.path.samefile(src, dst) and _fingerprint(src) == m["identity"]:
                duplicate_links.append(dst)
            elif src.exists() == dst.exists() or _fingerprint(src if src.exists() else dst) != m["identity"]:
                raise RuntimeError(f"Rollback conflict: {src} / {dst}")
            elif dst.exists():
                restore.append((dst, src, m["identity"]))
        generated = []
        for rel, digest in wal["generated_files"].items():
            path = _checked(root / _safe_rel(rel))
            if path.exists() and _sha256_file(path) != digest:
                raise RuntimeError(f"Rollback would remove modified output: {path}")
            generated.extend([path, _checked(path.with_name(path.name + ".migration-partial"))])
        stage = _checked(Path(wal["staging_dir"]))
        for t in wal["staged_tars"]:
            rel = _safe_rel(t["tar_rel"])
            src, dst = _checked(root / rel), _checked(stage / "payload" / rel)
            if src.exists() == dst.exists() or _fingerprint(src if src.exists() else dst) != t["identity"]:
                raise RuntimeError(f"Rollback conflict for staged tar: {src}")
        if wal["staged_tars"]:
            pending = [t["tar_rel"] for t in wal["staged_tars"] if (stage / "payload" / t["tar_rel"]).exists()]
            status = helper.get_status(stage, root=root)
            if status["pending_anomalies"] or (pending and not status["manifest_exists"]):
                raise RuntimeError("Trash manifest cannot account for staged payloads")
            for rel in pending:
                helper.restore_items(stage, item_selector=rel, root=root)
        for path in generated + duplicate_links:
            path.unlink(missing_ok=True)
        for dst, src, sig in restore:
            _move(dst, src, sig)
        for rel in wal["source_dirs"]:
            _checked(root / _safe_rel(rel)).mkdir(parents=True, exist_ok=True)
        for rel in sorted(wal["new_dirs"], key=lambda r: r.count("/"), reverse=True):
            path = _checked(root / _safe_rel(rel))
            if path.exists():
                path.rmdir()
        wal["status"] = "rolled_back"
        wal["rolled_back_at_utc"] = format_utc(utc_now())
        _write_json_atomic(map_path, wal)
        return {"restored_files": len(restore), "status": "rolled_back"}


def format_plan_summary(plan: dict[str, Any]) -> str:
    s = plan["summary"]
    lines = [
        f"# Topic Layout Migration Plan ({plan['mode']} / {','.join(plan['batches'])})",
        f"- Root: `{plan['root']}`",
        f"- Planned moves: `{s['planned_moves']}` files (`{s['total_bytes']:,}` B / `{s['total_bytes'] / 1024**3:.4f}` GiB)",
        f"- Conflicts: `{s['conflicts']}`",
    ]
    if "capture_records" in s:
        lines.append(
            f"- Backfilled JSONL: `{s['capture_records']}` captures, "
            f"`{s['event_records']}` events, `{s['invalidation_records']}` invalidations"
        )
    if s.get("p0_empty_dirs") or s.get("p0_staged_tars"):
        lines.append(
            f"- P0 cleanup: `{s['p0_empty_dirs']}` empty dirs, "
            f"`{s['p0_staged_tars']}` verified tars (`{s['p0_staged_tar_bytes'] / 1024**3:.4f}` GiB)"
        )
    if plan.get("warnings"):
        lines.append("\n## Warnings (Allowed Provisional Timestamps)")
        for w in plan["warnings"]:
            lines.append(f"- {w}")
    if plan["conflicts"]:
        lines.append("\n## Conflicts (Blocking Apply)")
        for c in plan["conflicts"]:
            lines.append(f"- {c}")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["workstation", "p16gen2"])
    ap.add_argument("--root", type=Path, help="Repository root (workstation) or D:/ (p16gen2).")
    ap.add_argument("--batches", nargs="+", help="Batches to include (W1 W2 or P0 P1 P2 P3 P4).")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--dry-run", action="store_true", help="Read-only plan only (default).")
    grp.add_argument("--apply", action="store_true", help="Execute migration (requires --confirm).")
    grp.add_argument("--rollback", action="store_true", help="Rollback from --map (requires --confirm).")
    ap.add_argument("--confirm", action="store_true", help="Explicit confirmation for --apply or --rollback.")
    ap.add_argument("--map", type=Path, default=None, help="Path to write/read MIGRATION_MAP.json.")
    ap.add_argument("--tar-staging-dir", type=Path, default=None, help="Staging dir for verified P0 .tar archives.")
    ap.add_argument("--check-tar-sha256", action="store_true", help="Verify SHA-256 on P0 .tar files even in --dry-run.")
    ap.add_argument(
        "--allow-provisional-mtime",
        action="store_true",
        help="Allow captures with no recorded JSON/filename timestamp or closed JSON session window (marked extra.time_uncertain=true).",
    )
    ap.add_argument("--dump-plan-json", type=Path, default=None, help="Optional path to save dry-run plan JSON.")
    args = ap.parse_args(argv)

    if args.rollback:
        if not args.confirm or args.map is None:
            ap.error("--rollback requires both --map and --confirm")
        res = rollback_migration(args.map, expected_root=args.root)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if not args.mode or args.root is None or not args.batches:
        ap.error("Planning and apply require --mode, --root and --batches")
    valid_batches = {"W1", "W2"} if args.mode == "workstation" else {"P0", "P1", "P2", "P3", "P4"}
    if set(b.upper() for b in args.batches) - valid_batches:
        ap.error("Invalid batch for selected mode")
    if args.mode == "workstation":
        plan = build_workstation_plan(args.root, args.batches)
    else:
        plan = build_p16_plan(
            args.root,
            args.batches,
            check_tar_sha256=args.check_tar_sha256 or args.apply,
            allow_provisional_mtime=args.allow_provisional_mtime,
        )

    if args.dump_plan_json is not None:
        dump = _checked(args.dump_plan_json.absolute())
        for rel in plan["source_dirs"] + plan["empty_dirs_to_remove"] + [m["target_topic"] for m in plan["moves"]]:
            if dump.is_relative_to(Path(plan["root"]) / _safe_rel(rel)):
                ap.error("--dump-plan-json must be outside data directories")
        dump.parent.mkdir(parents=True, exist_ok=True)
        with dump.open("x", encoding="utf-8") as fh:
            json.dump(plan, fh, ensure_ascii=False, allow_nan=False)

    print(format_plan_summary(plan))

    if args.apply:
        if not args.confirm:
            ap.error("--apply requires --confirm")
        if plan["conflicts"]:
            return 1
        map_path = args.map or (
            Path(r"D:\BBNC\_migration_logs") / f"20261202_{args.mode}_{'_'.join(plan['batches'])}_MIGRATION_MAP.json"
            if args.mode == "workstation"
            else Path(r"D:\_migration_logs") / f"20261202_{args.mode}_{'_'.join(plan['batches'])}_MIGRATION_MAP.json"
        )
        res = apply_plan(plan, map_path=map_path, tar_staging_dir=args.tar_staging_dir)
        print(f"APPLIED: status={res['status']} moves={len(res['moves'])} map={map_path}")
        return 0

    return 1 if plan["conflicts"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
