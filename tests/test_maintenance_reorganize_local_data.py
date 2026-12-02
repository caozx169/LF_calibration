"""Tests for scripts/maintenance/reorganize_local_data.py."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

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

    # 4. tmp/lfdisp_causes with exact carve-out summary_pred_old_new.txt (4,425 B),
    #    non-cache .py source / summaries (protected in COLD_ARCHIVE), + deletable binary cache
    carve_out = root / "tmp/lfdisp_causes/summary_pred_old_new.txt"
    carve_out.parent.mkdir(parents=True, exist_ok=True)
    carve_out.write_bytes(b"A" * 4425)
    causes_py = root / "tmp/lfdisp_causes/analyze_causes.py"
    causes_py.write_text("print('keep source')\n", encoding="utf-8")
    causes_junk = root / "tmp/lfdisp_causes/cache/probe.bin"
    causes_junk.parent.mkdir(parents=True, exist_ok=True)
    causes_junk.write_bytes(b"JUNK" * 10)

    # 5. Pure SAFE_DELETE tmp dir
    mer3_junk = root / "tmp/mer3_20261116_check/debug.npz"
    mer3_junk.parent.mkdir(parents=True, exist_ok=True)
    mer3_junk.write_bytes(b"NPZ")

    # 6. Active Nov 30-Dec 02 directory with kept unpacked data + 3 verified .tar carve-outs
    cache_root = root / "runs/20261201_dual_analysis/cache"
    tar_specs = (
        ("chunk1_white_atlas_lidar_meta.tar", "chunk1/white.npz", b"KEEP_CHUNK1"),
        ("chunk2_raw_rois_13x13.tar", "chunk2_13x13/roi.npz", b"KEEP_CHUNK2_13"),
        ("chunk2_raw_rois_9x9.tar", "chunk2_9x9/roi.npz", b"KEEP_CHUNK2_9"),
    )
    tar_files = []
    unpacked_files = []
    for tar_name, member_rel, payload in tar_specs:
        up = cache_root / member_rel
        up.parent.mkdir(parents=True, exist_ok=True)
        up.write_bytes(payload)
        unpacked_files.append(up)
        tf = cache_root / tar_name
        with tarfile.open(tf, "w") as archive:
            info = tarfile.TarInfo(name=member_rel)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        tar_files.append(tf)
    dual_keep = unpacked_files[0]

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
        "causes_py": causes_py,
        "causes_junk": causes_junk,
        "mer3_junk": mer3_junk,
        "dual_keep": dual_keep,
        "unpacked_13x13": unpacked_files[1],
        "unpacked_9x9": unpacked_files[2],
        "tar0": tar_files[0],
        "tar1": tar_files[1],
        "tar2": tar_files[2],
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
    assert "tmp/lfdisp_causes/analyze_causes.py" not in planned_rels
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
    with rld._staging_lock(staging):
        pass

    # Protected items remain untouched in place; staged items moved to staging.
    assert paths["v2_file"].exists()
    assert paths["er16_raw"].exists()
    assert paths["nl_jpg"].exists()
    assert paths["pbrt"].exists()
    assert paths["carve_out"].exists() and paths["carve_out"].stat().st_size == 4425
    assert paths["causes_py"].exists()
    assert paths["dual_keep"].exists()
    assert paths["tracked_py"].exists()
    assert not paths["mer3_junk"].exists()
    assert not paths["causes_junk"].exists()
    assert not paths["tar0"].exists()
    assert not paths["untracked_bin"].exists()

    manifest = json.loads((staging / "TRASH_MANIFEST.json").read_text(encoding="utf-8"))
    assert (staging / "README.md").exists()
    for item in manifest["items"]:
        for key in ("original_path", "staged_path", "size_bytes", "tier", "reason", "status", "staged_at_utc", "review_after_utc"):
            assert key in item
        assert item["status"] == "staged"

    # Status before expiration: active > 0, expired == 0.
    st_active = rld.get_status(staging, now=t0 + timedelta(days=1))
    assert st_active["staged_count"] == len(manifest["items"])
    assert st_active["expired_count"] == 0
    assert st_active["active_count"] == len(manifest["items"])

    # Restore single item.
    rld.restore_items(staging, item_selector="tmp/mer3_20261116_check", root=repo)
    assert paths["mer3_junk"].exists()

    # Refuses overwrite if destination already exists.
    paths["tar0"].write_bytes(b"CONFLICT")
    with pytest.raises(FileExistsError):
        rld.restore_items(staging, item_selector=str(paths["tar0"]), root=repo)
    paths["tar0"].unlink()

    # Restore all remaining items.
    rld.restore_items(staging, root=repo)
    assert paths["causes_junk"].exists()
    assert paths["tar0"].exists()
    assert paths["untracked_bin"].exists()
    assert rld.get_status(staging)["staged_count"] == 0

    # Re-stage and test --purge-expired (dry vs confirmed).
    rld.apply_staging(repo, staging, retention_days=14, now=t0)
    t_expired = t0 + timedelta(days=15)
    st_exp = rld.get_status(staging, now=t_expired)
    assert st_exp["expired_count"] == st_exp["staged_count"] > 0

    dry_purge = rld.purge_expired(staging, confirm_purge=False, now=t_expired, root=repo)
    assert dry_purge["expired_count"] == st_exp["staged_count"]
    assert dry_purge["purged_count"] == 0
    assert rld.get_status(staging, now=t_expired)["staged_count"] == st_exp["staged_count"]

    confirmed_purge = rld.purge_expired(staging, confirm_purge=True, now=t_expired, root=repo)
    assert confirmed_purge["purged_count"] == st_exp["staged_count"]
    assert rld.get_status(staging, now=t_expired)["staged_count"] == 0


def test_dry_run_mutually_exclusive_with_write_actions_and_zero_writes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    staging = tmp_path / "staging"
    repo.mkdir()
    _build_synthetic_repo(repo)
    before = _snapshot_tree(repo)

    for extra_flags in (
        ["--apply", "--confirm-stage"],
        ["--restore"],
        ["--status"],
        ["--purge-expired", "--confirm-purge"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            rld.main(["--root", str(repo), "--staging-dir", str(staging), "--dry-run", *extra_flags])
        assert exc_info.value.code != 0
        assert not staging.exists()
        assert _snapshot_tree(repo) == before

    # Verify real subprocess CLI also exits non-zero with zero disk writes.
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "scripts.maintenance.reorganize_local_data",
            "--root",
            str(repo),
            "--staging-dir",
            str(staging),
            "--dry-run",
            "--apply",
            "--confirm-stage",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert not staging.exists()
    assert _snapshot_tree(repo) == before


def test_git_ls_files_failure_aborts_apply_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    staging = tmp_path / "staging"
    repo.mkdir()
    paths = _build_synthetic_repo(repo)
    before = _snapshot_tree(repo)

    real_run = subprocess.run

    def _failing_git_ls_files(cmd, *args, **kwargs):
        if isinstance(cmd, (list, tuple)) and "ls-files" in cmd:
            return subprocess.CompletedProcess(cmd, returncode=128, stdout=b"", stderr=b"fatal: simulated git index failure")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(rld.subprocess, "run", _failing_git_ls_files)

    with pytest.raises(RuntimeError, match="git ls-files failed closed"):
        rld.build_plan(repo, staging)

    with pytest.raises(RuntimeError, match="git ls-files failed closed"):
        rld.apply_staging(repo, staging)

    assert not staging.exists()
    assert paths["tracked_py"].exists()
    assert paths["mer3_junk"].exists()
    assert _snapshot_tree(repo) == before


def test_crash_mid_batch_2nd_item_permission_error_status_restore_and_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    staging = tmp_path / "staging"
    repo.mkdir()
    paths = _build_synthetic_repo(repo)

    real_replace = os.replace
    payload_moves = 0

    def _fail_second_payload_replace(src, dst):
        nonlocal payload_moves
        src_p = Path(src)
        dst_p = Path(dst)
        # Allow atomic manifest/readme temp replacements; fail on the 2nd payload move.
        if not src_p.name.startswith("."):
            payload_moves += 1
            if payload_moves == 2:
                raise PermissionError("Simulated PermissionError on 2nd payload item")
        return real_replace(src, dst)

    monkeypatch.setattr(rld.os, "replace", _fail_second_payload_replace)

    t0 = datetime(2026, 12, 2, 18, 0, 0, tzinfo=timezone.utc)
    with pytest.raises(PermissionError, match="2nd payload item"):
        rld.apply_staging(repo, staging, retention_days=14, now=t0)

    # Kernel lock must be released even on failure.
    with rld._staging_lock(staging):
        pass

    # Manifest must exist immediately with 1st item staged and 2nd item staging_pending.
    mf_path = staging / "TRASH_MANIFEST.json"
    assert mf_path.exists()
    manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    statuses = [it["status"] for it in manifest["items"]]
    assert statuses.count("staged") == 1
    assert statuses.count("staging_pending") == 1
    first_item = next(it for it in manifest["items"] if it["status"] == "staged")
    second_item = next(it for it in manifest["items"] if it["status"] == "staging_pending")
    assert (staging / "payload" / first_item["rel_path"]).exists()
    assert not (repo / first_item["rel_path"]).exists()
    assert (repo / second_item["rel_path"]).exists()
    assert not (staging / "payload" / second_item["rel_path"]).exists()

    # --status sees the 1st already-moved item and does not count unmoved 2nd item as staged.
    st_mid = rld.get_status(staging, now=t0)
    assert st_mid["manifest_exists"] is True
    assert st_mid["staged_count"] == 1
    assert st_mid["total_bytes"] == first_item["size_bytes"]

    # Restore cleanly first, then test retry succeeds.
    monkeypatch.undo()
    restored = rld.restore_items(staging, root=repo)
    assert restored["restored_count"] == 1
    assert (repo / first_item["rel_path"]).exists()
    assert rld.get_status(staging)["staged_count"] == 0

    # Retry apply_staging after transient fault clears -> full batch succeeds.
    retried = rld.apply_staging(repo, staging, retention_days=14, now=t0)
    assert retried["staged_count"] >= 6
    assert paths["causes_py"].exists()
    assert not paths["mer3_junk"].exists()

    # Also verify crash-safe WAL during restore_items() when 2nd item fails with PermissionError.
    restore_moves = 0

    def _fail_second_restore_replace(src, dst):
        nonlocal restore_moves
        src_p = Path(src)
        if not src_p.name.startswith("."):
            restore_moves += 1
            if restore_moves == 2:
                raise PermissionError("Simulated PermissionError on 2nd restore item")
        return real_replace(src, dst)

    monkeypatch.setattr(rld.os, "replace", _fail_second_restore_replace)
    with pytest.raises(PermissionError, match="2nd restore item"):
        rld.restore_items(staging, root=repo)
    with rld._staging_lock(staging):
        pass
    mid_restore_manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    assert mid_restore_manifest["history"][-1]["status"] == "restored"
    assert any(it["status"] == "restoring" for it in mid_restore_manifest["items"])
    # Status reconciles 'restoring' (still in staging) as staged, and retry restores all remaining items.
    monkeypatch.undo()
    st_mid_restore = rld.get_status(staging, now=t0)
    assert st_mid_restore["staged_count"] == retried["staged_count"] - 1
    rld.restore_items(staging, root=repo)
    assert rld.get_status(staging, now=t0)["staged_count"] == 0


def test_crash_after_replace_before_manifest_update_reconciled_by_status_and_restore(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    staging = tmp_path / "staging"
    repo.mkdir()
    (repo / "tmp/mer3_20261116_check").mkdir(parents=True)
    f1 = repo / "tmp/mer3_20261116_check/a.npz"
    f1.write_bytes(b"DATA")

    # Simulate crash right after os.replace(src, dst) succeeded but before status='staged' persisted.
    t0 = datetime(2026, 12, 2, 18, 0, 0, tzinfo=timezone.utc)
    staging_payload = staging / "payload"
    dst = staging_payload / "tmp/mer3_20261116_check"
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.replace(repo / "tmp/mer3_20261116_check", dst)
    manifest = {
        "schema_version": "1.0",
        "root": str(repo),
        "staging_dir": str(staging),
        "created_at_utc": rld.format_utc(t0),
        "updated_at_utc": rld.format_utc(t0),
        "items": [
            {
                "original_path": str(repo / "tmp/mer3_20261116_check"),
                "rel_path": "tmp/mer3_20261116_check",
                "staged_path": str(dst),
                "size_bytes": 4,
                "file_count": 1,
                "item_type": "dir",
                "tier": "SAFE_DELETE",
                "reason": "test",
                "status": "staging_pending",
                "staged_at_utc": rld.format_utc(t0),
                "review_after_utc": rld.format_utc(t0 + timedelta(days=14)),
            }
        ],
        "history": [],
    }
    rld._save_manifest(staging, manifest)

    st = rld.get_status(staging, now=t0)
    assert st["staged_count"] == 1
    assert st["total_bytes"] == 4

    res = rld.restore_items(staging, root=repo)
    assert res["restored_count"] == 1
    assert f1.exists()
    assert rld.get_status(staging, now=t0)["staged_count"] == 0


def test_lockfile_blocks_concurrent_second_writer(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    staging = tmp_path / "staging"
    repo.mkdir()
    _build_synthetic_repo(repo)

    t0 = datetime(2026, 12, 2, 18, 0, 0, tzinfo=timezone.utc)
    rld.apply_staging(repo, staging, retention_days=14, now=t0)

    # Hold exclusive staging lock and verify apply, restore, and purge all refuse cleanly.
    with rld._staging_lock(staging):
        assert (staging / rld.LOCK_FILENAME).exists()
        with pytest.raises(RuntimeError, match="Staging lock already held"):
            rld.apply_staging(repo, staging, retention_days=14, now=t0)
        with pytest.raises(RuntimeError, match="Staging lock already held"):
            rld.restore_items(staging, root=repo)
        with pytest.raises(RuntimeError, match="Staging lock already held"):
            rld.purge_expired(staging, confirm_purge=True, now=t0 + timedelta(days=15), root=repo)

    # Lock is released on context exit without requiring unlink.
    with rld._staging_lock(staging):
        pass


def test_crash_os_exit_leaves_lockfile_but_allows_fresh_status_and_restore(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    staging = tmp_path / "staging"
    repo.mkdir()
    _build_synthetic_repo(repo)
    repo_root = Path(__file__).resolve().parents[1]

    crash_code = (
        "import os\n"
        "from pathlib import Path\n"
        "from scripts.maintenance import reorganize_local_data as rld\n"
        "real_replace = os.replace\n"
        "def _crash_after_first_payload(src, dst):\n"
        "    real_replace(src, dst)\n"
        "    if not Path(src).name.startswith('.'):\n"
        "        os._exit(37)\n"
        "rld.os.replace = _crash_after_first_payload\n"
        f"rld.apply_staging(Path(r'{str(repo)}'), Path(r'{str(staging)}'))\n"
    )
    crash_proc = subprocess.run(
        [sys.executable, "-B", "-c", crash_code],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert crash_proc.returncode == 37
    assert (staging / rld.LOCK_FILENAME).exists()

    st_proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "scripts.maintenance.reorganize_local_data",
            "--root",
            str(repo),
            "--staging-dir",
            str(staging),
            "--status",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert st_proc.returncode == 0, st_proc.stderr
    assert "staged=1 " in st_proc.stdout

    restore_proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "scripts.maintenance.reorganize_local_data",
            "--root",
            str(repo),
            "--staging-dir",
            str(staging),
            "--restore",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert restore_proc.returncode == 0, restore_proc.stderr
    assert "restored 1 item(s)" in restore_proc.stdout
    assert rld.get_status(staging, root=repo)["staged_count"] == 0


def test_live_subprocess_lock_blocks_concurrent_cli_apply_restore_purge(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    staging = tmp_path / "staging"
    repo.mkdir()
    _build_synthetic_repo(repo)
    repo_root = Path(__file__).resolve().parents[1]

    t0 = datetime(2026, 12, 2, 18, 0, 0, tzinfo=timezone.utc)
    rld.apply_staging(repo, staging, retention_days=14, now=t0)

    holder_code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from scripts.maintenance import reorganize_local_data as rld\n"
        f"with rld._staging_lock(Path(r'{str(staging)}')):\n"
        "    print('LOCKED', flush=True)\n"
        "    sys.stdin.readline()\n"
    )
    holder = subprocess.Popen(
        [sys.executable, "-B", "-c", holder_code],
        cwd=repo_root,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        ready = holder.stdout.readline().strip()
        assert ready == "LOCKED"

        for extra_flags in (
            ["--apply", "--confirm-stage"],
            ["--restore"],
            ["--purge-expired", "--confirm-purge"],
        ):
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "scripts.maintenance.reorganize_local_data",
                    "--root",
                    str(repo),
                    "--staging-dir",
                    str(staging),
                    *extra_flags,
                ],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode != 0
            assert "Staging lock already held" in (proc.stderr + proc.stdout)
    finally:
        if holder.stdin is not None:
            holder.stdin.write("release\n")
            holder.stdin.flush()
        holder.wait(timeout=5)
        assert holder.returncode == 0

    after_proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "scripts.maintenance.reorganize_local_data",
            "--root",
            str(repo),
            "--staging-dir",
            str(staging),
            "--restore",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert after_proc.returncode == 0, after_proc.stderr
    assert rld.get_status(staging, root=repo)["staged_count"] == 0


def test_purge_manifest_write_failure_reconciles_purging_and_preserves_siblings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    staging = tmp_path / "staging"
    repo.mkdir()
    repo_root = Path(__file__).resolve().parents[1]

    # Stage 2 items with short retention (1 day), then 1 sibling item with longer retention (14 days).
    exp1 = repo / "tmp/mer3_20261116_check/a.npz"
    exp2 = repo / "tmp/a1003_disk_20261125/b.log"
    for p, data in ((exp1, b"EXP1"), (exp2, b"EXP2")):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    t0 = datetime(2026, 12, 2, 18, 0, 0, tzinfo=timezone.utc)
    res_exp = rld.apply_staging(repo, staging, retention_days=1, now=t0)
    assert res_exp["staged_count"] == 2

    sib = repo / "tmp/mer3_warm_raw_reference/keep_me.bin"
    sib.parent.mkdir(parents=True, exist_ok=True)
    sib.write_bytes(b"SIBLING_DATA")
    res_sib = rld.apply_staging(repo, staging, retention_days=14, now=t0)
    assert res_sib["staged_count"] == 1

    t_mid = t0 + timedelta(days=2)
    real_save = rld._save_manifest
    save_calls = 0

    def _fail_post_delete_save(sdir: Path, manifest: dict) -> None:
        nonlocal save_calls
        save_calls += 1
        # Call 1 persists pre-delete status="purging" for 1st expired item;
        # Call 2 occurs right after deleting 1st item's payload.
        if save_calls == 2:
            raise OSError("Simulated disk full / OSError after 1st payload delete")
        return real_save(sdir, manifest)

    monkeypatch.setattr(rld, "_save_manifest", _fail_post_delete_save)
    with pytest.raises(OSError, match="Simulated disk full"):
        rld.purge_expired(staging, confirm_purge=True, now=t_mid, root=repo)
    monkeypatch.undo()

    # On disk: 1st expired item is in 'purging' with payload gone; 2nd expired & sibling remain 'staged'.
    raw_mf = json.loads((staging / "TRASH_MANIFEST.json").read_text(encoding="utf-8"))
    assert any(it["status"] == "purging" for it in raw_mf["items"])
    assert len(raw_mf["history"]) == 0

    # --status shows 0 anomalies, 1st reconciled as purged, 2nd still expired & staged, sibling active.
    st = rld.get_status(staging, now=t_mid, root=repo)
    assert st["pending_anomalies"] == []
    assert st["staged_count"] == 2
    assert st["expired_count"] == 1
    assert st["active_count"] == 1
    st_cli = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "scripts.maintenance.reorganize_local_data",
            "--root",
            str(repo),
            "--staging-dir",
            str(staging),
            "--status",
            "--now-utc",
            rld.format_utc(t_mid),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert st_cli.returncode == 0, st_cli.stderr
    assert "anomaly" not in st_cli.stdout.lower()
    assert "staged=2 " in st_cli.stdout

    # Retry --purge-expired --confirm-purge succeeds with 0 duplicate history entries.
    retry_proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "scripts.maintenance.reorganize_local_data",
            "--root",
            str(repo),
            "--staging-dir",
            str(staging),
            "--purge-expired",
            "--confirm-purge",
            "--now-utc",
            rld.format_utc(t_mid),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert retry_proc.returncode == 0, retry_proc.stderr
    assert "purged=1" in retry_proc.stdout

    mf_after = json.loads((staging / "TRASH_MANIFEST.json").read_text(encoding="utf-8"))
    purged_rels = [h["rel_path"] for h in mf_after["history"] if h["status"] == "purged"]
    assert len(purged_rels) == 2
    assert len(set(purged_rels)) == 2
    assert len(mf_after["items"]) == 1
    assert mf_after["items"][0]["status"] == "staged"

    # Sibling non-expired item remains intact and restorable via --restore.
    restore_proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "scripts.maintenance.reorganize_local_data",
            "--root",
            str(repo),
            "--staging-dir",
            str(staging),
            "--restore",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert restore_proc.returncode == 0, restore_proc.stderr
    assert sib.exists() and sib.read_bytes() == b"SIBLING_DATA"
    assert rld.get_status(staging, now=t_mid, root=repo)["staged_count"] == 0


def test_ancestor_junction_blocks_apply_restore_and_purge(tmp_path: Path) -> None:
    ext_target = tmp_path / "external_secret"
    ext_target.mkdir()
    precious = ext_target / "precious.txt"
    precious.write_text("KEEP_SECRET", encoding="utf-8")

    # 1. Ancestor junction inside staging payload blocks apply_staging.
    repo1 = tmp_path / "repo1"
    staging1 = tmp_path / "staging1"
    repo1.mkdir()
    (repo1 / "tmp/mer3_20261116_check").mkdir(parents=True)
    (repo1 / "tmp/mer3_20261116_check/a.npz").write_bytes(b"123")
    assert _create_dir_junction_or_symlink(staging1 / "payload/tmp", ext_target)

    with pytest.raises(RuntimeError, match="reparse-point|unsafe_path_or_reparse_ancestor"):
        rld.apply_staging(repo1, staging1)
    assert (repo1 / "tmp/mer3_20261116_check/a.npz").exists()
    assert precious.exists()

    # 2. Ancestor junction at repo restore destination blocks restore_items.
    repo2 = tmp_path / "repo2"
    staging2 = tmp_path / "staging2"
    repo2.mkdir()
    (repo2 / "tmp/mer3_20261116_check").mkdir(parents=True)
    (repo2 / "tmp/mer3_20261116_check/b.npz").write_bytes(b"456")
    t0 = datetime(2026, 12, 2, 18, 0, 0, tzinfo=timezone.utc)
    rld.apply_staging(repo2, staging2, retention_days=14, now=t0)
    (repo2 / "tmp").rmdir()
    assert _create_dir_junction_or_symlink(repo2 / "tmp", ext_target)

    with pytest.raises(RuntimeError, match="reparse-point"):
        rld.restore_items(staging2, root=repo2)
    assert not (ext_target / "mer3_20261116_check").exists()
    assert (staging2 / "payload/tmp/mer3_20261116_check/b.npz").exists()

    # 3. Ancestor junction inside staging payload blocks purge_expired.
    repo3 = tmp_path / "repo3"
    staging3 = tmp_path / "staging3"
    repo3.mkdir()
    (repo3 / "tmp/mer3_20261116_check").mkdir(parents=True)
    (repo3 / "tmp/mer3_20261116_check/c.npz").write_bytes(b"789")
    rld.apply_staging(repo3, staging3, retention_days=14, now=t0)
    # Replace staging3/payload/tmp with a junction pointing to external_secret.
    import shutil
    shutil.rmtree(staging3 / "payload/tmp")
    assert _create_dir_junction_or_symlink(staging3 / "payload/tmp", ext_target)

    with pytest.raises(RuntimeError, match="reparse-point"):
        rld.purge_expired(staging3, confirm_purge=True, now=t0 + timedelta(days=15), root=repo3)
    assert precious.exists()


def test_tampered_manifest_paths_and_relocated_manifest_rejected(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    other_repo = tmp_path / "other_repo"
    staging = tmp_path / "staging"
    relocated_staging = tmp_path / "relocated_staging"
    outside_victim = tmp_path / "outside_victim"
    repo.mkdir()
    other_repo.mkdir()
    (repo / "tmp/mer3_20261116_check").mkdir(parents=True)
    (repo / "tmp/mer3_20261116_check/a.npz").write_bytes(b"SAFE")

    t0 = datetime(2026, 12, 2, 18, 0, 0, tzinfo=timezone.utc)
    rld.apply_staging(repo, staging, retention_days=14, now=t0)

    mf_path = staging / "TRASH_MANIFEST.json"
    orig_manifest = json.loads(mf_path.read_text(encoding="utf-8"))

    # 1. Wrong --root rejected.
    with pytest.raises(RuntimeError, match="root mismatch"):
        rld.restore_items(staging, root=other_repo)

    # 2. Tampered original_path rejected.
    tampered_orig = json.loads(json.dumps(orig_manifest))
    tampered_orig["items"][0]["original_path"] = str(outside_victim / "pwned")
    mf_path.write_text(json.dumps(tampered_orig), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Tampered original_path"):
        rld.restore_items(staging, root=repo)
    assert not outside_victim.exists()

    # 3. Tampered staged_path rejected on both restore and purge.
    tampered_staged = json.loads(json.dumps(orig_manifest))
    tampered_staged["items"][0]["staged_path"] = str(outside_victim / "fake_staged")
    mf_path.write_text(json.dumps(tampered_staged), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Tampered or relocated staged_path"):
        rld.restore_items(staging, root=repo)
    with pytest.raises(RuntimeError, match="Tampered or relocated staged_path"):
        rld.purge_expired(staging, confirm_purge=True, now=t0 + timedelta(days=15), root=repo)

    # 4. Path traversal in rel_path rejected.
    tampered_rel = json.loads(json.dumps(orig_manifest))
    tampered_rel["items"][0]["rel_path"] = "../outside_victim"
    mf_path.write_text(json.dumps(tampered_rel), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Traversal"):
        rld.restore_items(staging, root=repo)

    # 5. Relocated manifest copied to another staging dir rejected.
    mf_path.write_text(json.dumps(orig_manifest), encoding="utf-8")
    relocated_staging.mkdir()
    (relocated_staging / "TRASH_MANIFEST.json").write_text(json.dumps(orig_manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="relocated or mismatched manifest"):
        rld.restore_items(relocated_staging, root=repo)
    with pytest.raises(RuntimeError, match="relocated or mismatched manifest"):
        rld.purge_expired(relocated_staging, confirm_purge=True, now=t0 + timedelta(days=15), root=repo)

    # Clean manifest restores normally.
    assert rld.restore_items(staging, root=repo)["restored_count"] == 1


def test_missing_or_mismatched_unpacked_sibling_downgrades_tar_from_safe_delete(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    staging = tmp_path / "staging"
    repo.mkdir()
    paths = _build_synthetic_repo(repo)

    # 1. Missing unpacked member/dir downgrades tar1 (chunk2_13x13) in build_plan.
    paths["unpacked_13x13"].unlink()
    # 2. Size mismatch downgrades tar0 (chunk1) in build_plan.
    paths["dual_keep"].write_bytes(b"DIFF_LEN_CONTENT")
    # 3. Same size, different bytes (SHA-256 mismatch) passes dry-run size check,
    #    but MUST be downgraded during apply_staging() SHA-256 verification!
    orig_len = len(paths["unpacked_9x9"].read_bytes())
    paths["unpacked_9x9"].write_bytes(b"X" * orig_len)

    plan = rld.build_plan(repo, staging)
    planned_rels = {it["rel_path"] for it in plan["safe_delete_plan"]["items"]}
    assert "runs/20261201_dual_analysis/cache/chunk1_white_atlas_lidar_meta.tar" not in planned_rels
    assert "runs/20261201_dual_analysis/cache/chunk2_raw_rois_13x13.tar" not in planned_rels
    assert "runs/20261201_dual_analysis/cache/chunk2_raw_rois_9x9.tar" in planned_rels

    downgraded = {
        p["rel_path"]: p for p in plan["protected_preserved"] if p.get("tier") == "KEEP_IN_PLACE" and p["rel_path"].endswith(".tar")
    }
    assert "runs/20261201_dual_analysis/cache/chunk1_white_atlas_lidar_meta.tar" in downgraded
    assert "runs/20261201_dual_analysis/cache/chunk2_raw_rois_13x13.tar" in downgraded

    # During apply_staging(), SHA-256 verification catches the corrupted chunk2_9x9 content and keeps tar2 in place!
    rld.apply_staging(repo, staging)
    assert paths["tar0"].exists()
    assert paths["tar1"].exists()
    assert paths["tar2"].exists()


def test_lfdisp_causes_py_and_docs_not_in_safe_delete(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    staging = tmp_path / "staging"
    repo.mkdir()

    py_top = repo / "tmp/lfdisp_causes/analyze_causes.py"
    py_mask = repo / "tmp/lfdisp_causes/analyze_mask_validity.py"
    py_proto = repo / "tmp/lfdisp_causes/cloud_metric_proto.py"
    py_obj = repo / "tmp/lfdisp_causes/objects/sam2_objects.py"
    py_in_cache = repo / "tmp/lfdisp_causes/cache/stray_script.py"
    txt_summary = repo / "tmp/lfdisp_causes/summary_causes.txt"
    txt_carve = repo / "tmp/lfdisp_causes/summary_pred_old_new.txt"
    tif_cache = repo / "tmp/lfdisp_causes/zproj_maskvalid/00001_z_proj.tif"
    npz_cache = repo / "tmp/lfdisp_causes/objects/v4_pred_1222.npz"
    bin_cache = repo / "tmp/lfdisp_causes/cache/probe.bin"

    for p, content in (
        (py_top, b"print('causes')\n"),
        (py_mask, b"print('mask')\n"),
        (py_proto, b"print('proto')\n"),
        (py_obj, b"print('sam2')\n"),
        (py_in_cache, b"print('stray')\n"),
        (txt_summary, b"summary\n"),
        (txt_carve, b"A" * 4425),
        (tif_cache, b"TIFDATA"),
        (npz_cache, b"NPZDATA"),
        (bin_cache, b"BINDATA"),
    ):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)

    plan = rld.build_plan(repo, staging)
    planned_rels = {it["rel_path"] for it in plan["safe_delete_plan"]["items"]}
    assert "tmp/lfdisp_causes/zproj_maskvalid" in planned_rels
    assert "tmp/lfdisp_causes/objects/v4_pred_1222.npz" in planned_rels
    assert "tmp/lfdisp_causes/cache/probe.bin" in planned_rels
    assert "tmp/lfdisp_causes" not in planned_rels
    assert "tmp/lfdisp_causes/cache" not in planned_rels
    assert "tmp/lfdisp_causes/cache/stray_script.py" not in planned_rels
    for protected in (py_top, py_mask, py_proto, py_obj, py_in_cache, txt_summary, txt_carve):
        assert protected.relative_to(repo).as_posix() not in planned_rels

    rld.apply_staging(repo, staging)
    for protected in (py_top, py_mask, py_proto, py_obj, py_in_cache, txt_summary, txt_carve):
        assert protected.exists()
    assert not tif_cache.exists()
    assert not npz_cache.exists()
    assert not bin_cache.exists()


def test_partial_purge_failure_keeps_purging_blocks_restore_preserves_sibling_and_resumes_purge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    staging = tmp_path / "staging"
    repo.mkdir()
    repo_root = Path(__file__).resolve().parents[1]

    partial_rel = "tmp/mer3_20261116_check"
    sibling_rel = "tmp/mer3_warm_raw_reference"
    partial_dir = repo / partial_rel
    partial_dir.mkdir(parents=True)
    for fname, payload in (("a.txt", b"AAAAA"), ("b.txt", b"BBBBB"), ("c.txt", b"CCCCC")):
        (partial_dir / fname).write_bytes(payload)

    t0 = datetime(2026, 12, 2, 18, 0, 0, tzinfo=timezone.utc)
    res1 = rld.apply_staging(repo, staging, retention_days=1, now=t0)
    assert res1["staged_count"] == 1

    sib_dir = repo / sibling_rel
    sib_dir.mkdir(parents=True)
    sib_payload = b"SIBLING_INTACT_PAYLOAD"
    (sib_dir / "keep.bin").write_bytes(sib_payload)
    res2 = rld.apply_staging(repo, staging, retention_days=14, now=t0)
    assert res2["staged_count"] == 1

    staged_partial_dir = staging / "payload" / partial_rel
    staged_c = staged_partial_dir / "c.txt"
    t_exp = t0 + timedelta(days=2)

    # Trigger a real partial shutil.rmtree failure: delete a.txt and b.txt, fail on c.txt.
    if os.name == "nt":
        with open(staged_c, "rb"):
            with pytest.raises(PermissionError):
                rld.purge_expired(staging, confirm_purge=True, now=t_exp, root=repo)
    else:
        real_rmtree = rld.shutil.rmtree

        def _partial_rmtree(path, *args, **kwargs):
            p = Path(path)
            if p == staged_partial_dir:
                (p / "a.txt").unlink(missing_ok=True)
                (p / "b.txt").unlink(missing_ok=True)
                raise PermissionError("Simulated partial rmtree failure on c.txt")
            return real_rmtree(path, *args, **kwargs)

        monkeypatch.setattr(rld.shutil, "rmtree", _partial_rmtree)
        with pytest.raises(PermissionError, match="c.txt"):
            rld.purge_expired(staging, confirm_purge=True, now=t_exp, root=repo)
        monkeypatch.undo()

    # After lock/error clears: a.txt & b.txt are gone, c.txt remains, manifest stays 'purging'.
    assert not (staged_partial_dir / "a.txt").exists()
    assert not (staged_partial_dir / "b.txt").exists()
    assert staged_c.exists()
    raw_mf = json.loads((staging / "TRASH_MANIFEST.json").read_text(encoding="utf-8"))
    partial_entry = next(it for it in raw_mf["items"] if it["rel_path"] == partial_rel)
    assert partial_entry["status"] == "purging"
    assert not any(h["rel_path"] == partial_rel for h in raw_mf["history"])

    # get_status() must NOT revert 'purging' to 'staged' or count its stale 15 bytes.
    st = rld.get_status(staging, now=t_exp, root=repo)
    assert st["staged_count"] == 1
    assert st["total_bytes"] == len(sib_payload)
    assert st["active_count"] == 1
    assert st["expired_count"] == 0
    assert len(st["pending_anomalies"]) == 1
    assert st["pending_anomalies"][0]["rel_path"] == partial_rel
    assert st["pending_anomalies"][0]["status"] == "purging"
    assert st["pending_anomalies"][0]["issue"] == "purge_incomplete"
    assert "incomplete purge" in st["reminder"].lower()

    st_cli = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "scripts.maintenance.reorganize_local_data",
            "--root",
            str(repo),
            "--staging-dir",
            str(staging),
            "--status",
            "--now-utc",
            rld.format_utc(t_exp),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert st_cli.returncode == 0, st_cli.stderr
    assert "staged=1 " in st_cli.stdout
    assert "anomaly:" in st_cli.stdout
    assert "issue=purge_incomplete" in st_cli.stdout

    # Explicitly selecting the partial 'purging' item for restore must refuse.
    with pytest.raises(RuntimeError, match="non-restorable state 'purging'"):
        rld.restore_items(staging, item_selector=partial_rel, root=repo)
    assert not (repo / partial_rel).exists()

    # Sibling restoration with explicit --item succeeds independently while partial item stays 'purging'.
    res_sib = rld.restore_items(staging, item_selector=sibling_rel, root=repo)
    assert res_sib["restored_count"] == 1
    assert (repo / sibling_rel / "keep.bin").read_bytes() == sib_payload
    assert not (repo / partial_rel).exists()

    # Verify history has zero 'restored' entries for partial_rel so far.
    mf_mid = json.loads((staging / "TRASH_MANIFEST.json").read_text(encoding="utf-8"))
    assert not any(h["rel_path"] == partial_rel and h["status"] == "restored" for h in mf_mid["history"])

    # Restore-all when ONLY the partial 'purging' item remains does NOT restore c.txt or log 'restored'.
    res_only_partial = rld.restore_items(staging, root=repo)
    assert res_only_partial["restored_count"] == 0
    assert len(res_only_partial["skipped_anomalies"]) == 1
    assert res_only_partial["skipped_anomalies"][0]["rel_path"] == partial_rel
    assert staged_c.exists()
    assert not (repo / partial_rel).exists()
    mf_after_restore = json.loads((staging / "TRASH_MANIFEST.json").read_text(encoding="utf-8"))
    assert not any(h["rel_path"] == partial_rel and h["status"] == "restored" for h in mf_after_restore["history"])
    assert any(it["rel_path"] == partial_rel and it["status"] == "purging" for it in mf_after_restore["items"])

    # Dry purge listing includes interrupted 'purging' item even before review_after_utc.
    dry_resume = rld.purge_expired(staging, confirm_purge=False, now=t0, root=repo)
    assert dry_resume["expired_count"] == 1
    assert dry_resume["purged_count"] == 0
    assert dry_resume["resumed_purging_count"] == 1
    assert dry_resume["expired"][0]["rel_path"] == partial_rel

    # Confirmed purge resumes cleanup, deletes c.txt and directory, and transitions cleanly to 'purged'.
    res_resume = rld.purge_expired(staging, confirm_purge=True, now=t0, root=repo)
    assert res_resume["expired_count"] == 1
    assert res_resume["purged_count"] == 1
    assert res_resume["resumed_purging_count"] == 1
    assert not staged_partial_dir.exists()

    st_final = rld.get_status(staging, now=t_exp, root=repo)
    assert st_final["staged_count"] == 0
    assert st_final["pending_anomalies"] == []

    mf_final = json.loads((staging / "TRASH_MANIFEST.json").read_text(encoding="utf-8"))
    assert mf_final["items"] == []
    partial_hist = [h for h in mf_final["history"] if h["rel_path"] == partial_rel]
    assert len(partial_hist) == 1
    assert partial_hist[0]["status"] == "purged"


def test_restore_all_preserves_healthy_sibling_while_skipping_partial_purging(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    staging = tmp_path / "staging"
    repo.mkdir()

    partial_rel = "tmp/mer3_20261116_check"
    sibling_rel = "tmp/mer3_warm_raw_reference"
    (repo / partial_rel).mkdir(parents=True)
    for fname, payload in (("a.txt", b"111"), ("b.txt", b"222"), ("c.txt", b"333")):
        (repo / partial_rel / fname).write_bytes(payload)
    t0 = datetime(2026, 12, 2, 18, 0, 0, tzinfo=timezone.utc)
    assert rld.apply_staging(repo, staging, retention_days=1, now=t0)["staged_count"] == 1

    sib_data = b"HEALTHY_SIBLING_BYTES"
    (repo / sibling_rel).mkdir(parents=True)
    (repo / sibling_rel / "sib.bin").write_bytes(sib_data)
    assert rld.apply_staging(repo, staging, retention_days=14, now=t0)["staged_count"] == 1

    staged_c = staging / "payload" / partial_rel / "c.txt"
    t_exp = t0 + timedelta(days=2)
    if os.name == "nt":
        with open(staged_c, "rb"):
            with pytest.raises(PermissionError):
                rld.purge_expired(staging, confirm_purge=True, now=t_exp, root=repo)
    else:
        (staging / "payload" / partial_rel / "a.txt").unlink()
        (staging / "payload" / partial_rel / "b.txt").unlink()
        mf = json.loads((staging / "TRASH_MANIFEST.json").read_text(encoding="utf-8"))
        for it in mf["items"]:
            if it["rel_path"] == partial_rel:
                it["status"] = "purging"
        rld._save_manifest(staging, mf)

    # Restore-all without --item must restore the healthy sibling cleanly and skip the partial 'purging' item.
    res = rld.restore_items(staging, root=repo)
    assert res["restored_count"] == 1
    assert res["restored"][0]["rel_path"] == sibling_rel
    assert (repo / sibling_rel / "sib.bin").read_bytes() == sib_data
    assert len(res["skipped_anomalies"]) == 1
    assert res["skipped_anomalies"][0]["rel_path"] == partial_rel
    assert not (repo / partial_rel).exists()
    assert staged_c.exists()

    mf_after = json.loads((staging / "TRASH_MANIFEST.json").read_text(encoding="utf-8"))
    assert [h["rel_path"] for h in mf_after["history"] if h["status"] == "restored"] == [sibling_rel]
    assert len(mf_after["items"]) == 1
    assert mf_after["items"][0]["rel_path"] == partial_rel
    assert mf_after["items"][0]["status"] == "purging"

    # apply_staging refuses new staging while partial 'purging' anomaly remains unresolved,
    # and succeeds once confirmed purge finishes cleanup.
    with pytest.raises(RuntimeError, match="Unresolved staging manifest anomalies"):
        rld.apply_staging(repo, staging, retention_days=14, now=t0)
    assert rld.purge_expired(staging, confirm_purge=True, now=t0, root=repo)["purged_count"] == 1
    assert rld.apply_staging(repo, staging, retention_days=14, now=t0)["staged_count"] == 1


