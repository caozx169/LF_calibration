"""Tests for scripts/maintenance/reorganize_local_data.py."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess

import pytest

from scripts.maintenance import reorganize_local_data as rld


def _snapshot_tree(root: Path) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    for dp, dns, fns in os.walk(root, followlinks=False):
        dns[:] = [d for d in dns if not rld.is_reparse_point(Path(dp) / d)]
        for fn in fns:
            fp = Path(dp) / fn
            if not rld.is_reparse_point(fp):
                out[fp.relative_to(root).as_posix()] = fp.read_bytes()
    return out


def _create_dir_junction_or_symlink(link_path: Path, target_path: Path) -> bool:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        res = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link_path), str(target_path)],
            capture_output=True,
            check=False,
        )
        if res.returncode == 0:
            return True
    try:
        os.symlink(target_path, link_path, target_is_directory=True)
        return True
    except OSError:
        return False


def _build_synthetic_repo(root: Path) -> dict[str, Path]:
    # 1. Protected V2 file & ancestor inside runs/calibration/
    v2_file = root / "runs/calibration/20260930_corner_2x2_half_table/summary.json"
    v2_file.parent.mkdir(parents=True, exist_ok=True)
    v2_file.write_text('{"ok": true}\n', encoding="utf-8")

    # 2. Protected ER-16 tree
    er16_raw = root / "runs/mars65_20261015_apertures/source_raw/F2.8/frame0.raw"
    er16_raw.parent.mkdir(parents=True, exist_ok=True)
    er16_raw.write_bytes(b"\x01" * 16)

    # 3. Protected CROSS_REPO_LFDISP_NL
    nl_jpg = root / "tmp/lfdisp_nlsynth/p2/dist_final.jpg"
    nl_jpg.parent.mkdir(parents=True, exist_ok=True)
    nl_jpg.write_bytes(b"JPEG")
    pbrt = root / "tmp/dl_pbrt/scene.pbrt"
    pbrt.parent.mkdir(parents=True, exist_ok=True)
    pbrt.write_text("WorldBegin\n", encoding="utf-8")

    # 4. tmp/lfdisp_causes with exact carve-out summary_pred_old_new.txt (4,425 B) + deletable sibling
    carve_out = root / "tmp/lfdisp_causes/summary_pred_old_new.txt"
    carve_out.parent.mkdir(parents=True, exist_ok=True)
    carve_out.write_bytes(b"A" * 4425)
    causes_junk = root / "tmp/lfdisp_causes/cache/probe.bin"
    causes_junk.parent.mkdir(parents=True, exist_ok=True)
    causes_junk.write_bytes(b"JUNK" * 10)

    # 5. Pure SAFE_DELETE tmp dir
    mer3_junk = root / "tmp/mer3_20261116_check/debug.npz"
    mer3_junk.parent.mkdir(parents=True, exist_ok=True)
    mer3_junk.write_bytes(b"NPZ")

    # 6. Active Nov 30-Dec 02 directory with kept unpacked data + 3 .tar carve-outs
    dual_keep = root / "runs/20261201_dual_analysis/cache/chunk1/white.npz"
    dual_keep.parent.mkdir(parents=True, exist_ok=True)
    dual_keep.write_bytes(b"KEEP")
    tar_files = []
    for name in (
        "chunk1_white_atlas_lidar_meta.tar",
        "chunk2_raw_rois_13x13.tar",
        "chunk2_raw_rois_9x9.tar",
    ):
        tf = root / "runs/20261201_dual_analysis/cache" / name
        tf.write_bytes(b"TAR_" + name.encode("ascii"))
        tar_files.append(tf)

    # 7. Git-tracked file inside archive/debug_probes_202605 alongside untracked output
    tracked_py = root / "archive/debug_probes_202605/compare_robust.py"
    tracked_py.parent.mkdir(parents=True, exist_ok=True)
    tracked_py.write_text("print('tracked')\n", encoding="utf-8")
    untracked_bin = root / "archive/debug_probes_202605/large_dump.bin"
    untracked_bin.write_bytes(b"UNTRACKED")

    subprocess.run(["git", "init"], cwd=root, capture_output=True, check=True)
    subprocess.run(["git", "add", "archive/debug_probes_202605/compare_robust.py"], cwd=root, capture_output=True, check=True)

    return {
        "v2_file": v2_file,
        "er16_raw": er16_raw,
        "nl_jpg": nl_jpg,
        "pbrt": pbrt,
        "carve_out": carve_out,
        "causes_junk": causes_junk,
        "mer3_junk": mer3_junk,
        "dual_keep": dual_keep,
        "tar0": tar_files[0],
        "tracked_py": tracked_py,
        "untracked_bin": untracked_bin,
    }


def test_dry_run_protects_carve_outs_junctions_and_makes_zero_writes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    staging = tmp_path / "staging"
    repo.mkdir()
    paths = _build_synthetic_repo(repo)

    # Add a junction/symlink inside a SAFE_DELETE dir pointing to an external protected target.
    ext_target = tmp_path / "external_protected"
    ext_target.mkdir()
    (ext_target / "precious.txt").write_text("DO_NOT_DELETE", encoding="utf-8")
    junc_path = repo / "tmp/a1003_disk_20261125/link_to_ext"
    assert _create_dir_junction_or_symlink(junc_path, ext_target)

    # Also add a normal file in tmp/a1003_disk_20261125 so the sibling is staged while junction is skipped.
    sibling_junk = repo / "tmp/a1003_disk_20261125/scratch.log"
    sibling_junk.write_text("log", encoding="utf-8")

    before = _snapshot_tree(repo)
    rc = rld.main(["--root", str(repo), "--staging-dir", str(staging)])
    assert rc == 0
    assert not staging.exists()
    assert _snapshot_tree(repo) == before

    plan = rld.build_plan(repo, staging)
    planned_rels = {it["rel_path"] for it in plan["safe_delete_plan"]["items"]}

    # Planned SAFE_DELETE items respect every carve-out.
    assert "tmp/lfdisp_causes/cache" in planned_rels
    assert "tmp/lfdisp_causes" not in planned_rels
    assert "tmp/lfdisp_causes/summary_pred_old_new.txt" not in planned_rels
    assert "tmp/mer3_20261116_check" in planned_rels
    assert "tmp/a1003_disk_20261125/scratch.log" in planned_rels
    assert "tmp/a1003_disk_20261125" not in planned_rels
    assert "archive/debug_probes_202605/large_dump.bin" in planned_rels
    assert "archive/debug_probes_202605/compare_robust.py" not in planned_rels
    assert "runs/20261201_dual_analysis/cache/chunk1_white_atlas_lidar_meta.tar" in planned_rels
    assert "runs/20261201_dual_analysis/cache/chunk1/white.npz" not in planned_rels
    assert "tmp/lfdisp_nlsynth" not in planned_rels
    assert "tmp/dl_pbrt" not in planned_rels
    assert "runs/mars65_20261015_apertures" not in planned_rels
    assert "runs/calibration/20260930_corner_2x2_half_table/summary.json" not in planned_rels
    assert "tmp/a1003_disk_20261125/link_to_ext" in plan["skipped_reparse_points"]
    assert (ext_target / "precious.txt").exists()


def test_case_collision_and_long_path_conflicts_detected(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    staging = tmp_path / "staging"
    repo.mkdir()
    junk = repo / "tmp/mer3_warm_raw_reference/TestFile.txt"
    junk.parent.mkdir(parents=True, exist_ok=True)
    junk.write_text("x", encoding="utf-8")

    # Pre-populate staging payload with a case-colliding path.
    colliding = staging / "payload/tmp/mer3_warm_raw_reference"
    colliding.mkdir(parents=True, exist_ok=True)
    (colliding / "testfile.txt").write_text("already_there", encoding="utf-8")

    plan = rld.build_plan(repo, staging)
    conflict_types = {c["type"] for c in plan["conflicts"]}
    assert "destination_exists_or_case_collision" in conflict_types

    with pytest.raises(RuntimeError):
        rld.apply_staging(repo, staging)

    # Also test >= 240 char path warning/conflict.
    long_staging = tmp_path / ("s" * 210)
    plan_long = rld.build_plan(repo, long_staging)
    assert any(c["type"] == "path_too_long" for c in plan_long["conflicts"])


def test_apply_requires_confirm_and_full_stage_status_restore_purge_roundtrip(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    staging = tmp_path / "staging"
    repo.mkdir()
    paths = _build_synthetic_repo(repo)

    # --apply without --confirm-stage must fail with zero writes.
    assert rld.main(["--root", str(repo), "--staging-dir", str(staging), "--apply"]) == 2
    assert not staging.exists()
    assert paths["mer3_junk"].exists()

    # Stage at t0.
    t0 = datetime(2026, 12, 2, 18, 0, 0, tzinfo=timezone.utc)
    res = rld.apply_staging(repo, staging, retention_days=14, now=t0)
    assert res["staged_count"] >= 6

    # Protected items remain untouched in place; staged items moved to staging.
    assert paths["v2_file"].exists()
    assert paths["er16_raw"].exists()
    assert paths["nl_jpg"].exists()
    assert paths["pbrt"].exists()
    assert paths["carve_out"].exists() and paths["carve_out"].stat().st_size == 4425
    assert paths["dual_keep"].exists()
    assert paths["tracked_py"].exists()
    assert not paths["mer3_junk"].exists()
    assert not paths["causes_junk"].exists()
    assert not paths["tar0"].exists()
    assert not paths["untracked_bin"].exists()

    manifest = json.loads((staging / "TRASH_MANIFEST.json").read_text(encoding="utf-8"))
    assert (staging / "README.md").exists()
    for item in manifest["items"]:
        for key in ("original_path", "staged_path", "size_bytes", "tier", "reason", "staged_at_utc", "review_after_utc"):
            assert key in item

    # Status before expiration: active > 0, expired == 0.
    st_active = rld.get_status(staging, now=t0 + timedelta(days=1))
    assert st_active["staged_count"] == len(manifest["items"])
    assert st_active["expired_count"] == 0
    assert st_active["active_count"] == len(manifest["items"])

    # Restore single item.
    rld.restore_items(staging, item_selector="tmp/mer3_20261116_check")
    assert paths["mer3_junk"].exists()

    # Refuses overwrite if destination already exists.
    paths["tar0"].write_bytes(b"CONFLICT")
    with pytest.raises(FileExistsError):
        rld.restore_items(staging, item_selector=str(paths["tar0"]))
    paths["tar0"].unlink()

    # Restore all remaining items.
    rld.restore_items(staging)
    assert paths["causes_junk"].exists()
    assert paths["tar0"].exists()
    assert paths["untracked_bin"].exists()
    assert rld.get_status(staging)["staged_count"] == 0

    # Re-stage and test --purge-expired (dry vs confirmed).
    rld.apply_staging(repo, staging, retention_days=14, now=t0)
    t_expired = t0 + timedelta(days=15)
    st_exp = rld.get_status(staging, now=t_expired)
    assert st_exp["expired_count"] == st_exp["staged_count"] > 0

    dry_purge = rld.purge_expired(staging, confirm_purge=False, now=t_expired)
    assert dry_purge["expired_count"] == st_exp["staged_count"]
    assert dry_purge["purged_count"] == 0
    assert rld.get_status(staging, now=t_expired)["staged_count"] == st_exp["staged_count"]

    confirmed_purge = rld.purge_expired(staging, confirm_purge=True, now=t_expired)
    assert confirmed_purge["purged_count"] == st_exp["staged_count"]
    assert rld.get_status(staging, now=t_expired)["staged_count"] == 0
