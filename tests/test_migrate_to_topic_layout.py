"""Unit tests for scripts/maintenance/migrate_to_topic_layout.py (dry-run, apply, rollback)."""

from __future__ import annotations

import json
import io
import os
from pathlib import Path
import subprocess
import tarfile

import pytest

from lf_common.capture_store import CaptureStore
from scripts.maintenance import migrate_to_topic_layout as mtl
from scripts.maintenance import reorganize_local_data as trash


def _write(path: Path, data: bytes | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_bytes(data)


def test_workstation_w1_w2_apply_and_full_rollback(tmp_path: Path) -> None:
    # Populate minimal W1 + W2 fixture mirroring real workstation layout
    for wm in mtl.WORKSTATION_MAPPINGS:
        for src_rel, _ in wm.sources:
            _write(tmp_path / src_rel / "capture_note.txt", f"note for {src_rel}\n")
            _write(tmp_path / src_rel / "summary.json", json.dumps({"src": src_rel}))

    before_files = {
        str(p.relative_to(tmp_path)).replace("\\", "/"): p.read_bytes()
        for p in sorted(tmp_path.rglob("*"))
        if p.is_file()
    }

    plan = mtl.build_workstation_plan(tmp_path, ["W1", "W2"])
    assert plan["conflicts"] == []
    assert plan["summary"]["planned_moves"] == len(before_files)

    map_path = tmp_path / "_logs" / "w1w2_map.json"
    res = mtl.apply_plan(plan, map_path=map_path)
    assert res["status"] == "completed"
    # W2 root capture_note.txt preserved for build_evidence_package.py
    assert (tmp_path / "runs/20261202_m9_rgb_white/capture_note.txt").is_file()
    assert (tmp_path / "runs/20261202_m9_pupil_edge/capture_note.txt").is_file()
    # W1 merged dual notes.md
    notes = (tmp_path / "runs/20261130_dual_board2/notes.md").read_text(encoding="utf-8")
    assert "20261130_board2_quad_30m" in notes
    assert "20261130_board2_fov_lidar_30m_9x9" in notes
    # Old dirs pruned cleanly
    assert not (tmp_path / "runs/20261130_white_matrix_9x8").exists()

    # Rollback restores exact original files bit-for-bit
    rb = mtl.rollback_migration(map_path)
    assert rb["status"] == "rolled_back"
    assert rb["restored_files"] == len(before_files)
    after_files = {
        str(p.relative_to(tmp_path)).replace("\\", "/"): p.read_bytes()
        for p in sorted(tmp_path.rglob("*"))
        if p.is_file() and not str(p.relative_to(tmp_path)).startswith("_logs")
    }
    assert after_files == before_files


def test_p16_p0_empty_dirs_and_tar_sha256_parity_and_mismatch(tmp_path: Path, monkeypatch) -> None:
    # Create both P0 empty dirs
    for rel in mtl.P16_EMPTY_DIRS_P0:
        (tmp_path / rel).mkdir(parents=True, exist_ok=True)

    # Create 1 matching tar + unpacked sibling
    unpacked = tmp_path / "20261130_cache/chunk1"
    _write(unpacked / "a.json", b'{"ok": 1}')
    _write(unpacked / "sub/b.npz", b"NPZDATA")
    tar_path = tmp_path / "20261130_cache/chunk1_white_atlas_lidar_meta.tar"
    monkeypatch.setattr(mtl, "P16_TAR_CARVE_OUTS_P0", mtl.P16_TAR_CARVE_OUTS_P0[:1])
    with tarfile.open(tar_path, "w") as tf:
        tf.add(unpacked / "a.json", arcname="a.json")
        tf.add(unpacked / "sub/b.npz", arcname="sub/b.npz")

    plan = mtl.build_p16_plan(tmp_path, ["P0"], check_tar_sha256=True)
    assert plan["conflicts"] == []
    assert len(plan["empty_dirs_to_remove"]) == 2
    assert len(plan["tar_staging_plan"]) == 1

    # Corrupt unpacked file byte (same length!) -> SHA-256 check catches it!
    _write(unpacked / "sub/b.npz", b"NPZXXXX")
    bad_plan = mtl.build_p16_plan(tmp_path, ["P0"], check_tar_sha256=True)
    assert any("SHA-256 mismatch" in c for c in bad_plan["conflicts"])

    # Restore exact bytes and test apply + rollback
    _write(unpacked / "sub/b.npz", b"NPZDATA")
    good_plan = mtl.build_p16_plan(tmp_path, ["P0"], check_tar_sha256=True)
    map_path = tmp_path / "_logs/p0_map.json"
    staging_dir = tmp_path / "_trash/p0_tars"
    res = mtl.apply_plan(good_plan, map_path=map_path, tar_staging_dir=staging_dir)
    assert res["status"] == "completed"
    assert not tar_path.exists()
    assert not (tmp_path / mtl.P16_EMPTY_DIRS_P0[0]).exists()
    assert (staging_dir / "TRASH_MANIFEST.json").is_file()
    assert (staging_dir / "README.md").is_file()
    assert trash.get_status(staging_dir, root=tmp_path)["staged_count"] == 1
    manifest = staging_dir / "TRASH_MANIFEST.json"
    original_manifest = manifest.read_bytes()
    edited = json.loads(original_manifest)
    edited["items"][0]["staged_path"] = str(tmp_path / "unrelated.tar")
    manifest.write_text(json.dumps(edited), encoding="utf-8")
    with pytest.raises(RuntimeError, match="staged_path"):
        mtl.rollback_migration(map_path)
    assert not tar_path.exists()
    manifest.write_bytes(original_manifest)
    for action in ["--status", "--restore"]:
        assert trash.main(["--staging-dir", str(staging_dir), "--root", str(tmp_path), action]) == 0
    assert tar_path.is_file()

    assert mtl.main(["--rollback", "--map", str(map_path), "--confirm"]) == 0
    assert tar_path.is_file()
    assert (tmp_path / mtl.P16_EMPTY_DIRS_P0[0]).is_dir()


@pytest.mark.parametrize("fail_at", [None, "captures.jsonl", "calib_9x9_b1_frozen.json"])
def test_p16_p1_p2_p3_special_cases_apply_and_rollback(tmp_path: Path, monkeypatch, fail_at) -> None:
    # Build targeted subset fixture covering Astra's 4 tricky structural traps:
    # 1. P1 corridor outer pos_01 LiDAR covering 2 inner focus steps
    c13 = tmp_path / "20261130/corridor_range_45m_20261201_000615_CFR24070004"
    _write(c13 / "capture_note.txt", "corridor 13x13\n")
    _write(c13 / "pos_01/lidar_points.npz", b"LIDAR1")
    _write(c13 / "pos_01/station_meta.json", json.dumps({"timestamp": "2026-12-01T00:10:00", "exp_ms": 20}))
    _write(c13 / "pos_01/s001_z33738_f33100_mfocus/frame_00.tiff", b"F0")
    _write(c13 / "pos_01/s002_z33738_f32920_mfocus/frame_00.tiff", b"F1")
    c9 = tmp_path / "20261130/corridor_range_45m_9x9_20261201_CFR24070002"
    _write(c9 / "capture_note.txt", "corridor 9x9\n")
    _write(c9 / "pos_01/lidar_points.npz", b"LIDAR2")
    _write(c9 / "pos_01/s001_z23900_f33100_mfocus/frame_00.tiff", b"F2")
    for path in [*c13.glob("pos_01/s*"), *c9.glob("pos_01/s*"), c9 / "pos_01"]:
        if path.is_dir():
            _write(path / "station_meta.json", '{"captured_at":"2026-12-01T00:11:00"}')

    # 2. P2 dark bare vs covered with identically named master_dark_0020ms.npy
    db = tmp_path / "20261201/dark_9x9_pla_cap_20261201_155755_CFR24070002"
    dc = tmp_path / "20261201/dark_9x9_pla_cap_covered_20261201_162407_CFR24070002"
    for d, lbl in ((db, "bare"), (dc, "covered")):
        _write(d / "capture_note.txt", f"dark {lbl}\n")
        _write(d / "masters/master_dark_0020ms.npy", f"M_{lbl}".encode())
        _write(d / "raw_tif/exp_0020ms/dark_exp0020ms_00.tif", f"R_{lbl}".encode())
        _write(d / "dark_summary.json", json.dumps({"exposures": [{"exp_ms": 20, "frames": [
            {"file": "raw_tif/exp_0020ms/dark_exp0020ms_00.tif", "captured_at_utc": "2026-12-01T08:10:02Z"}
        ]}]}))

    # 3. P2 B1 campaign with _trash_occluded, white_paired, _4f_bringup, and calib_9x9_b1_frozen.json
    b1 = tmp_path / "20261201/b1_9x9_4f_campaign"
    _write(b1 / "capture_note.txt", "b1\n")
    _write(b1 / "pos_001/lf_00.tiff", b"B1F0")
    _write(b1 / "pos_001/meta.json", json.dumps({"timestamp": "2026-12-01T20:00:00", "exp_ms": 50}))
    _write(b1 / "_trash_occluded/pos_006/lf_00.tiff", b"OCC")
    _write(b1 / "white_paired/white_00.tiff", b"WH0")
    for folder in ["_trash_occluded/pos_006", "white_paired"]:
        _write(b1 / folder / "meta.json", '{"captured_at":"2026-12-01T20:01:00"}')
    _write(b1 / "white_paired/mla_centers_refined.npy", b"CTR")
    _write(b1 / "white_paired/white_net_f32.npy", b"WNET")
    _write(
        b1 / "calib_9x9_b1_frozen.json",
        json.dumps({
            "centers_path": r"D:\20261201\b1_9x9_4f_campaign\white_paired\mla_centers_refined.npy",
            "dark_path": r"D:\20261201\dark_9x9_pla_cap_20261201_155755_CFR24070002\masters",
            "white_path": r"D:\20261201\b1_9x9_4f_campaign\white_paired\white_net_f32.npy",
        }),
    )
    br = tmp_path / "20261201/_4f_bringup"
    _write(br / "chk_20261201_120000.jpg", b"JPG")
    _write(br / "mla_centers_9x9_20261201.npy", b"CTR0")

    # 4. P3 11/27 main batch with log-only undone pos_001
    m27 = tmp_path / "20261127/lf_lidar_4f_100m"
    _write(
        m27 / "session_manifest.jsonl",
        json.dumps({"station": "pos_001_20261127_144205_precheck_undo", "note": "precheck_undo"}) + "\n"
        + json.dumps({"station": "pos_002_20261127_145417"}) + "\n",
    )
    _write(m27 / "pos_002_20261127_145417/lf_raw.tif", b"T27")
    _write(m27 / "pos_002_20261127_145417/lidar_points.npz", b"L27")
    frozen = b1 / "calib_9x9_b1_frozen.json"
    frozen.write_bytes(b"\xef\xbb\xbf" + frozen.read_bytes() + b"\r\n")

    # Plan only the 4 topics whose sources we populated using _plan_p16_topic directly
    selected_topics = {
        "20261130_dual_corridor45m",
        "20261201_m9_dark_pla_cap",
        "20261201_m9_4f_100m_b1",
        "20261127_m13_4f_100m",
    }
    orig_mappings = mtl.P16_TOPIC_MAPPINGS
    filtered = []
    for m in orig_mappings:
        if m.target_topic in selected_topics:
            existing_srcs = tuple(s for s in m.sources if (tmp_path / s.rel_path).exists())
            filtered.append(mtl.P16TopicMapping(m.batch, m.target_topic, existing_srcs))

    before_files = {
        str(p.relative_to(tmp_path)).replace("\\", "/"): p.read_bytes()
        for p in sorted(tmp_path.rglob("*"))
        if p.is_file()
    }

    mtl.P16_TOPIC_MAPPINGS = tuple(filtered)
    try:
        plan = mtl.build_p16_plan(tmp_path, ["P1", "P2", "P3"])
        assert plan["conflicts"] == []
        assert plan["summary"]["planned_moves"] == len(before_files)

        map_path = tmp_path / "_logs/p123_map.json"
        if fail_at:
            publish = mtl._publish

            def interrupted(path, data):
                publish(path, data)
                if path.name == fail_at:
                    raise OSError("injected after publication")

            monkeypatch.setattr(mtl, "_publish", interrupted)
            with pytest.raises(OSError, match="injected"):
                mtl.apply_plan(plan, map_path=map_path)
            mtl.rollback_migration(map_path)
            assert {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*")
                    if p.is_file() and "_logs" not in p.parts} == before_files
            return
        res = mtl.apply_plan(plan, map_path=map_path)
        assert res["status"] == "completed"

        # Verify corridor outer_pos linking
        corr_store = CaptureStore(tmp_path / "20261130_dual_corridor45m")
        corr_caps = corr_store.iter_captures()
        inner_linked = [c for c in corr_caps if (c.get("extra") or {}).get("outer_pos") == "pos_01"]
        assert len(inner_linked) == 3  # 2 from m13 + 1 from m9

        # Verify dark bare vs covered masters separated cleanly
        assert (tmp_path / "20261201_m9_dark_pla_cap/analysis/bare/masters/master_dark_0020ms.npy").read_bytes() == b"M_bare"
        assert (tmp_path / "20261201_m9_dark_pla_cap/analysis/covered/masters/master_dark_0020ms.npy").read_bytes() == b"M_covered"

        # Verify B1 _trash_occluded invalidated, refs hoisted, frozen calib rewritten + backed up
        b1_store = CaptureStore(tmp_path / "20261201_m9_4f_100m_b1")
        valid_b1 = b1_store.iter_captures(include_invalid=False)
        all_b1 = b1_store.iter_captures(include_invalid=True)
        assert len(all_b1) == len(valid_b1) + 1
        assert (tmp_path / "20261201_m9_4f_100m_b1/analysis/refs/mla_centers_refined.npy").is_file()
        assert (tmp_path / "20261201_m9_4f_100m_b1/analysis/refs/mla_centers_9x9_20261201.npy").is_file()
        rewritten = json.loads((tmp_path / "20261201_m9_4f_100m_b1/analysis/b1_campaign/calib_9x9_b1_frozen.json").read_text(encoding="utf-8"))
        assert rewritten["dark_path"] == r"D:\20261201_m9_dark_pla_cap\analysis\bare\masters"
        assert (tmp_path / "20261201_m9_4f_100m_b1/analysis/b1_campaign/calib_9x9_b1_frozen.legacy_paths.json").is_file()

        # Verify 11/27 log-only undo event recorded
        m27_recs = CaptureStore(tmp_path / "20261127_m13_4f_100m").read_records(strict=True)
        assert any(r.get("record_type") == "event" and "precheck_undo" in r.get("detail", "") for r in m27_recs)

        # Rollback restores bit-for-bit identical original tree (including original calib_9x9_b1_frozen.json!)
        rb = mtl.rollback_migration(map_path)
        assert rb["status"] == "rolled_back"
        after_files = {
            str(p.relative_to(tmp_path)).replace("\\", "/"): p.read_bytes()
            for p in sorted(tmp_path.rglob("*"))
            if p.is_file()
            and not str(p.relative_to(tmp_path)).startswith("_logs")
            and p.name != ".capture_store.lock"
        }
        assert after_files == before_files
    finally:
        mtl.P16_TOPIC_MAPPINGS = orig_mappings


def test_interruption_after_move_500_and_during_rollback(tmp_path, monkeypatch):
    src = tmp_path / "runs/legacy"
    originals = {f"{i:03}.bin": str(i).encode() for i in range(502)}
    for name, data in originals.items():
        _write(src / name, data)
    (src / "originally_empty").mkdir()
    monkeypatch.setattr(mtl, "WORKSTATION_MAPPINGS", (
        mtl.WorkstationMapping("W1", "runs/new", (("runs/legacy", ""),)),))
    plan = mtl.build_workstation_plan(tmp_path, ["W1"])
    journal = tmp_path / "log/map.json"
    move = mtl._move
    calls = 0

    def interrupt(*args):
        nonlocal calls
        move(*args)
        calls += 1
        if calls in (500, 503):
            raise OSError("injected after rename")

    monkeypatch.setattr(mtl, "_move", interrupt)
    with pytest.raises(OSError, match="after rename"):
        mtl.apply_plan(plan, map_path=journal)
    with pytest.raises(OSError, match="after rename"):
        mtl.rollback_migration(journal)
    assert mtl.rollback_migration(journal)["restored_files"] == 497
    assert mtl.rollback_migration(journal)["restored_files"] == 0
    assert {p.name: p.read_bytes() for p in src.glob("*.bin")} == originals
    assert (src / "originally_empty").is_dir()
    assert not (tmp_path / "runs/new").exists()


@pytest.mark.parametrize("condition", ["extra", "missing", "duplicate", "link", "absolute", "parent", "drive"])
def test_tar_exact_membership(tmp_path, condition):
    unpacked, archive = tmp_path / "unpacked", tmp_path / "data.tar"
    _write(unpacked / "frame", b"a")
    with tarfile.open(archive, "w") as tf:
        tf.add(unpacked / "frame", arcname="frame")
        if condition == "extra":
            _write(unpacked / "new", b"x")
        elif condition == "missing":
            (unpacked / "frame").unlink()
        elif condition == "link":
            item = tarfile.TarInfo("linked")
            item.type, item.linkname = tarfile.SYMTYPE, "frame"
            tf.addfile(item)
        else:
            name = {"absolute": "/frame", "parent": "../frame", "drive": "D:/frame", "duplicate": "frame"}[condition]
            item = tarfile.TarInfo(name)
            item.size = 1
            tf.addfile(item, io.BytesIO(b"a"))
    assert not mtl.verify_tar_parity(archive, unpacked, check_sha256=True)["ok"]


def test_time_and_hardware_evidence(tmp_path):
    local = mtl._metadata({"timestamp_local": "2026-12-02 00:01:02.123", "exposure_ms": 50}, "station.json")
    assert mtl.format_utc(local["dt"]) == "2026-12-01T16:01:02.123000Z"
    assert local["exp_ms"] == 50
    utc = mtl._metadata({"frames": [{"received_at_utc": "2026-11-16T13:14:50.196900+00:00"}]}, "sample.json")
    assert mtl.format_utc(utc["dt"]) == "2026-11-16T13:14:50.196900Z"
    _write(tmp_path / "fov_lidar_summary.json", json.dumps({
        "camera_sn": "CFR24070004", "stations": [{"station": "pos_01", "camera_sn": "CFR24070002",
            "lf_steps": [{"dir": "s001", "t_frames_unix": [1.5], "focus_step": 33000}]}]}))
    step = mtl._summary_metadata(tmp_path)["pos_01/s001"]
    assert step["camera_sn"] == "CFR24070002" and step["focus_pos"] == 33000
    assert step["dt"].timestamp() == 1.5


def test_tar_rejects_linked_extraction_tree(tmp_path):
    payload = tmp_path / "outside"
    _write(payload / "file", b"x")
    archive = tmp_path / "data.tar"
    with tarfile.open(archive, "w") as tf:
        tf.add(payload / "file", arcname="sub/file")
    unpacked = tmp_path / "unpacked"
    unpacked.mkdir()
    link = unpacked / "sub"
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(payload)], check=True)
    else:
        link.symlink_to(payload, target_is_directory=True)
    assert not mtl.verify_tar_parity(archive, unpacked, check_sha256=True)["ok"]


def test_interrupted_tar_staging_uses_native_restore(tmp_path, monkeypatch):
    rel, unpacked = mtl.P16_TAR_CARVE_OUTS_P0[0]
    monkeypatch.setattr(mtl, "P16_TAR_CARVE_OUTS_P0", ((rel, unpacked),))
    for name in mtl.P16_EMPTY_DIRS_P0:
        (tmp_path / name).mkdir(parents=True)
    _write(tmp_path / unpacked / "file", b"original")
    archive = tmp_path / rel
    with tarfile.open(archive, "w") as tf:
        tf.add(tmp_path / unpacked / "file", arcname="file")
    original = archive.read_bytes()
    plan = mtl.build_p16_plan(tmp_path, ["P0"])
    move = mtl._move

    def interrupt(*args):
        move(*args)
        raise OSError("interrupted after staging rename")

    monkeypatch.setattr(mtl, "_move", interrupt)
    journal, stage = tmp_path / "log/map.json", tmp_path / "staging"
    with pytest.raises(OSError, match="staging rename"):
        mtl.apply_plan(plan, map_path=journal, tar_staging_dir=stage)
    assert trash.get_status(stage, root=tmp_path)["staged_count"] == 1
    mtl.rollback_migration(journal)
    assert archive.read_bytes() == original
    assert trash.get_status(stage, root=tmp_path)["pending_anomalies"] == []


def test_undated_frame_and_mean_array(tmp_path, monkeypatch):
    source = "legacy_20261201_010000"
    _write(tmp_path / source / "pos_01/frame_00.tif", b"frame")
    _write(tmp_path / source / "pos_01/lf_raw_mean_f32.npy", b"mean")
    monkeypatch.setattr(mtl, "P16_TOPIC_MAPPINGS", (mtl.P16TopicMapping(
        "P1", "topic", (mtl.P16SourceSpec(source, "CFR24070002", "data", "old"),)),))
    plan = mtl.build_p16_plan(tmp_path, ["P1"])
    assert any("mtime only" in problem for problem in plan["conflicts"])
    cap, = plan["captures_by_topic"]["topic"]
    assert cap["extra"]["time_source"] == "file_mtime_utc"
    assert cap["extra"]["time_uncertain"] is True
    assert len(cap["files"]) == 1
    assert any(m["dst_rel"] == "topic/analysis/old/pos_01/lf_raw_mean_f32.npy" for m in plan["moves"])
    with pytest.raises(RuntimeError, match="Conflicting plan"):
        mtl.apply_plan(plan, map_path=tmp_path / "logs/map.json")
    assert not (tmp_path / "topic").exists()

    # Explicit opt-in allows provisional mtime captures with warning & provenance flag
    plan_opt = mtl.build_p16_plan(tmp_path, ["P1"], allow_provisional_mtime=True)
    assert plan_opt["conflicts"] == []
    assert plan_opt["summary"]["provisional_mtime_captures"] == 1
    assert plan_opt["summary"]["provisional_mtime_allowed"] is True
    assert len(plan_opt["warnings"]) == 1


def test_session_window_and_exact_batch_timestamps(tmp_path, monkeypatch):
    # 1. Exact white_meta.json + manifest.jsonl
    src_b1 = tmp_path / "b1_src"
    _write(src_b1 / "white_paired" / "white_00.tiff", b"white0")
    _write(src_b1 / "white_paired" / "white_meta.json", json.dumps({"captured_at": "2026-12-01T21:50:43", "exp_ms": 30}))
    _write(src_b1 / "cb_000.tif", b"cb0")
    _write(src_b1 / "manifest.jsonl", json.dumps({"file": "cb_000.tif", "timestamp": "2026-11-25 16:27:40", "exp_ms": 50}) + "\n")

    # 2. Closed session window (scan_summary.json) with 1 in-window station and 1 post-scan retake outside window
    src_scan = tmp_path / "scan_src"
    _write(src_scan / "scan_summary.json", json.dumps({
        "session": "board2_quad_30m_20261130_224530_CFR24070004",
        "duration_sec": 100.0,
        "camera": {"sn": "CFR24070004"},
        "stations": [
            {"dir": "s001_z33738_f32750", "zoom_step": 33738, "focus_step": 32750, "exposure_ms": 30.0},
            {"dir": "s002_z33738_f33000", "zoom_step": 33738, "focus_step": 33000, "exposure_ms": 30.0},
        ],
    }))
    f1 = src_scan / "s001_z33738_f32750" / "frame_00.tiff"
    f2 = src_scan / "s002_z33738_f33000" / "frame_00.tiff"
    _write(f1, b"frame1")
    _write(f2, b"frame2")
    # 2026-11-30 22:45:30 UTC+8 == 2026-11-30T14:45:30Z
    from datetime import datetime, timezone
    t_start = datetime(2026, 11, 30, 14, 45, 30, tzinfo=timezone.utc).timestamp()
    os.utime(f1, (t_start + 20.0, t_start + 20.0))      # inside [0, 100+60]
    os.utime(f2, (t_start + 250.0, t_start + 250.0))    # outside window (retake)

    # 3. Per-card closed window via session_state.json
    src_expb = tmp_path / "expb_src"
    _write(src_expb / "session_state.json", json.dumps({
        "meta": {"sn": "CFR24070002", "black_level": 80.0, "gain_db": 0.0},
        "z200_step": 23900,
        "cards": {
            "OPEN": {
                "captured_local": "2026-12-02 14:46:37",
                "exposure_ms": 80.0,
                "stations": [{"dir": "s01_f33820", "focus_step": 33820, "elapsed_s": 36.1}],
            }
        },
    }))
    fb = src_expb / "OPEN" / "s01_f33820" / "frame_00.tif"
    _write(fb, b"expb")
    t_expb = datetime(2026, 12, 2, 6, 46, 10, tzinfo=timezone.utc).timestamp()  # 14:46:10 UTC+8
    os.utime(fb, (t_expb, t_expb))

    monkeypatch.setattr(mtl, "P16_TOPIC_MAPPINGS", (
        mtl.P16TopicMapping("P1", "topic_b1", (mtl.P16SourceSpec("b1_src", "CFR24070002", "data", "b1"),)),
        mtl.P16TopicMapping("P1", "topic_scan", (mtl.P16SourceSpec("scan_src", "CFR24070004", "data", "scan"),)),
        mtl.P16TopicMapping("P1", "topic_expb", (mtl.P16SourceSpec("expb_src", "CFR24070002", "data", "expb"),)),
    ))
    plan = mtl.build_p16_plan(tmp_path, ["P1"], allow_provisional_mtime=False)
    # Only the 1 out-of-window retake in topic_scan should conflict
    assert len(plan["conflicts"]) == 1
    assert "topic_scan" in plan["conflicts"][0]

    b1_caps = {c["extra"]["time_source"]: c for c in plan["captures_by_topic"]["topic_b1"]}
    assert "json:white_meta.json:captured_at" in b1_caps
    assert "json:manifest.jsonl:timestamp" in b1_caps

    scan_caps = {c["extra"]["time_source"]: c for c in plan["captures_by_topic"]["topic_scan"]}
    assert "file_mtime_in_session_window" in scan_caps
    assert "session_window_utc" in scan_caps["file_mtime_in_session_window"]["extra"]
    assert scan_caps["file_mtime_utc"]["extra"]["time_uncertain"] is True

    expb_cap, = plan["captures_by_topic"]["topic_expb"]
    assert expb_cap["extra"]["time_source"] == "file_mtime_in_session_window"
    assert expb_cap["extra"]["session_window_utc"] == ["2026-12-02T06:46:00.900000Z", "2026-12-02T06:46:37Z"]
    assert expb_cap["focus_pos"] == 33820
    assert expb_cap["zoom_pos"] == 23900
