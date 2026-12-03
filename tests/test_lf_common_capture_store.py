"""Unit tests for lf_common.capture_store (session-less flat raw layout + captures.jsonl)."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

import pytest

from lf_common.camera import MARS_MLA_SN_MAP
from lf_common.capture_store import (
    CAMERA_SN_TO_TAG,
    CaptureStore,
    add_capture_store_args,
    resolve_camera_identity,
)


def _utc(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)


def test_camera_sn_map_sync_with_camera_module() -> None:
    assert CAMERA_SN_TO_TAG[MARS_MLA_SN_MAP[13]] == "m13"
    assert CAMERA_SN_TO_TAG[MARS_MLA_SN_MAP[9]] == "m9"
    assert CAMERA_SN_TO_TAG["MAE26070011"] == "mer3"


def test_resolve_camera_identity_and_mismatch_rejection() -> None:
    assert resolve_camera_identity(camera_sn="CFR24070002") == ("CFR24070002", "m9")
    assert resolve_camera_identity(camera_tag="m13") == ("CFR24070004", "m13")
    assert resolve_camera_identity(camera_sn="CFR24070004", camera_tag="m13") == ("CFR24070004", "m13")
    with pytest.raises(ValueError, match="mismatch"):
        resolve_camera_identity(camera_sn="CFR24070002", camera_tag="m13")


def test_lazy_creation_and_cleanup_if_empty(tmp_path: Path) -> None:
    exp = tmp_path / "20261202_empty_viewer"
    store = CaptureStore(exp)
    assert not exp.exists()
    assert store.read_records() == []
    assert store.iter_captures() == []
    assert not exp.exists()

    # Allocate creates raw/, but exiting without saving cleans up empty dirs cleanly.
    alloc = store.allocate_capture("data", camera_sn="CFR24070002", captured_at=_utc(2026, 12, 2, 10, 0, 0))
    assert store.raw_dir.is_dir()
    assert not any(p.exists() for p in alloc.paths)
    assert store.cleanup_if_empty() is True
    assert not store.raw_dir.exists()
    assert not exp.exists()


def test_restart_resumes_seq_and_binds_multifile_station(tmp_path: Path) -> None:
    exp = tmp_path / "20261202_9x9_4f_b1"
    s1 = CaptureStore(exp)

    a1 = s1.allocate_capture(
        "dark",
        camera_sn="CFR24070002",
        captured_at=_utc(2026, 12, 2, 12, 0, 0),
        ext=".tiff",
    )
    assert a1.seq == 1
    assert a1.files == ("20261202T120000Z_0001_dark_m9.tiff",)
    a1.paths[0].write_bytes(b"DARK1")
    rec1 = s1.append_capture(
        role="dark",
        files=a1.files,
        capture_id=a1.capture_id,
        seq=a1.seq,
        captured_at=a1.captured_at_utc,
        camera_sn="CFR24070002",
        exp_ms=20.0,
        gain_db=0.0,
        black_level=80.0,
        pixel_format="Mono12",
        temp_sensor_c=29.5,
    )
    assert rec1["seq"] == 1

    # Simulate Viewer restart: brand new CaptureStore on the same topic directory.
    s2 = CaptureStore(exp)
    a2 = s2.allocate_capture(
        "data",
        camera_sn="CFR24070002",
        captured_at=_utc(2026, 12, 2, 12, 5, 0),
        parts=[("lf0", ".tiff"), ("lf1", ".tiff"), ("lidar0", ".npz")],
    )
    assert a2.seq == 2
    assert a2.files == (
        "20261202T120500Z_0002_data_m9_lf0.tiff",
        "20261202T120500Z_0002_data_m9_lf1.tiff",
        "20261202T120500Z_0002_data_m9_lidar0.npz",
    )
    for p in a2.paths:
        p.write_bytes(b"PAYLOAD")
    rec2 = s2.append_capture(
        role="data",
        files=a2.files,
        capture_id=a2.capture_id,
        seq=a2.seq,
        captured_at=a2.captured_at_utc,
        camera_sn="CFR24070002",
        exp_ms=20.0,
        gain_db=0.0,
        black_level=80.0,
        pixel_format="Mono12",
        temp_sensor_c=30.0,
        zoom_pos=33738,
        focus_pos=32310,
        tag="ST01",
    )
    assert rec2["files"] == list(a2.files)
    assert s2.cleanup_if_empty() is False

    # Even if a crashed write left an untracked seq file in raw/, restart skips past it.
    (exp / "raw" / "20261202T120600Z_0005_data_m9.tiff").write_bytes(b"ORPHAN")
    a3 = CaptureStore(exp).allocate_capture("data", camera_sn="CFR24070002", captured_at=_utc(2026, 12, 2, 12, 7, 0))
    assert a3.seq == 6


def test_security_and_validation_guards(tmp_path: Path) -> None:
    exp = tmp_path / "20261202_guards"
    store = CaptureStore(exp)

    with pytest.raises(ValueError, match="flat basename"):
        store.append_capture(role="data", files=["../escape.tiff"], verify_files_exist=False)

    with pytest.raises(ValueError, match="flat basename"):
        store.append_capture(role="data", files=["sub/file.tiff"], verify_files_exist=False)

    with pytest.raises(ValueError, match="Reserved"):
        store.append_capture(role="data", files=["captures.jsonl"], verify_files_exist=False)

    with pytest.raises(FileNotFoundError):
        store.append_capture(role="data", files=["missing.tiff"], verify_files_exist=True)

    store.raw_dir.mkdir(parents=True, exist_ok=True)
    (store.raw_dir / "ok.tiff").write_bytes(b"X")
    with pytest.raises(ValueError, match="Non-finite"):
        store.append_capture(role="data", files=["ok.tiff"], exp_ms=float("nan"))

    rec = store.append_capture(role="data", files=["ok.tiff"], capture_id="cap_unique_1", seq=1)
    with pytest.raises(ValueError, match="Duplicate capture_id"):
        store.append_capture(role="data", files=["ok.tiff"], capture_id=rec["capture_id"], seq=2)


def test_invalidate_and_events_mirror_notes(tmp_path: Path) -> None:
    exp = tmp_path / "20261202_events"
    store = CaptureStore(exp)
    store.append_event("power_on", "Powered on MARS 9x9 at 3F", at=_utc(2026, 12, 2, 13, 0, 0), camera_sn="CFR24070002")
    assert store.notes_path.is_file()
    notes_txt = store.notes_path.read_text(encoding="utf-8")
    assert "power_on" in notes_txt
    assert "CFR24070002" in notes_txt

    a = store.allocate_capture("data", camera_sn="CFR24070002", captured_at=_utc(2026, 12, 2, 13, 1, 0))
    a.paths[0].write_bytes(b"BAD")
    rec = store.append_capture(role="data", files=a.files, capture_id=a.capture_id, seq=a.seq, captured_at=a.captured_at_utc, camera_sn="CFR24070002")

    assert len(store.iter_captures()) == 1
    store.invalidate(rec["capture_id"], "pedestrian crossed corridor", at=_utc(2026, 12, 2, 13, 1, 10))
    assert store.iter_captures() == []
    all_caps = store.iter_captures(include_invalid=True)
    assert len(all_caps) == 1
    assert all_caps[0]["valid"] is False
    assert all_caps[0]["invalid_reason"] == "pedestrian crossed corridor"

    with pytest.raises(KeyError):
        store.invalidate("nonexistent_id", "typo")


def test_find_matching_ref_physics_and_hardware_change_barrier(tmp_path: Path) -> None:
    exp = tmp_path / "20261202_matching"
    store = CaptureStore(exp)
    t0 = _utc(2026, 12, 2, 14, 0, 0)

    def add_cap(offset_min: int, role: str, **hw) -> dict:
        ts = t0 + timedelta(minutes=offset_min)
        alloc = store.allocate_capture(role, camera_sn=hw["camera_sn"], captured_at=ts)
        alloc.paths[0].write_bytes(b"FRAME")
        return store.append_capture(
            role=role,
            files=alloc.files,
            capture_id=alloc.capture_id,
            seq=alloc.seq,
            captured_at=ts,
            **hw,
        )

    base_hw = dict(
        camera_sn="CFR24070002",
        lens="Nikon_70_200E",
        gain_db=0.0,
        black_level=80.0,
        pixel_format="Mono12",
        aperture="F2.8",
    )

    dark_20 = add_cap(0, "dark", exp_ms=20.0, temp_sensor_c=28.0, temp_mainboard_c=35.0, **base_hw)
    white_before = add_cap(2, "white", exp_ms=14.0, zoom_pos=33738, focus_pos=32310, temp_sensor_c=28.2, **base_hw)
    data_1 = add_cap(5, "data", exp_ms=20.0, zoom_pos=33738, focus_pos=32310, temp_sensor_c=28.6, temp_mainboard_c=36.0, **base_hw)

    # Dark matches exp/gain/BL/SN even though dark has zoom_pos=None and data has zoom_pos=33738.
    dm = store.find_matching_ref(data_1, "dark")
    assert dm is not None
    assert dm.ref["capture_id"] == dark_20["capture_id"]
    assert dm.dt_s == pytest.approx(300.0)
    assert dm.d_temp_sensor_c == pytest.approx(0.6)
    assert dm.d_temp_mainboard_c == pytest.approx(1.0)

    # White matches lens/zoom/focus/aperture while ignoring different exp_ms (14 vs 20 ms).
    wm = store.find_matching_ref(data_1, "white")
    assert wm is not None
    assert wm.ref["capture_id"] == white_before["capture_id"]
    assert wm.dt_s == pytest.approx(180.0)

    # Different focus_pos fails closed (returns None instead of silently reusing wrong focus white).
    data_diff_focus = add_cap(6, "data", exp_ms=20.0, zoom_pos=33738, focus_pos=32920, temp_sensor_c=28.7, **base_hw)
    assert store.find_matching_ref(data_diff_focus, "white") is None

    # Hardware change event (lens touched) blocks pre-event white, but leaves dark valid when narrowed to ["white"].
    store.append_event(
        "hardware_change",
        "touched focus ring and remounted lens",
        at=t0 + timedelta(minutes=10),
        camera_sn="CFR24070002",
        invalidates_roles=["white"],
    )
    data_after = add_cap(12, "data", exp_ms=20.0, zoom_pos=33738, focus_pos=32310, temp_sensor_c=29.0, **base_hw)
    assert store.find_matching_ref(data_after, "white") is None
    assert store.find_matching_ref(data_after, "white", allow_across_hardware_change=True) is not None
    assert store.find_matching_ref(data_after, "dark") is not None

    # After capturing a fresh post-change white, matching picks the new white.
    white_after = add_cap(13, "white", exp_ms=14.0, zoom_pos=33738, focus_pos=32310, temp_sensor_c=29.1, **base_hw)
    wm2 = store.find_matching_ref(data_after, "white")
    assert wm2 is not None
    assert wm2.ref["capture_id"] == white_after["capture_id"]
    assert wm2.dt_s == pytest.approx(-60.0)


def test_corrupted_jsonl_strict_vs_recovery(tmp_path: Path) -> None:
    exp = tmp_path / "20261202_corrupt"
    store = CaptureStore(exp)
    a = store.allocate_capture("data", camera_sn="CFR24070002", captured_at=_utc(2026, 12, 2, 15, 0, 0))
    a.paths[0].write_bytes(b"OK")
    store.append_capture(role="data", files=a.files, capture_id=a.capture_id, seq=a.seq, captured_at=a.captured_at_utc, camera_sn="CFR24070002")

    # Simulate power-loss truncated final line.
    with open(store.manifest_path, "a", encoding="utf-8") as fh:
        fh.write('{"record_type": "capture", "truncated')

    with pytest.raises(ValueError, match="Corrupted JSONL"):
        store.read_records(strict=True)

    recovered = store.read_records(strict=False)
    assert len(recovered) == 1
    assert recovered[0]["capture_id"] == a.capture_id


def test_concurrent_thread_allocations_are_unique(tmp_path: Path) -> None:
    exp = tmp_path / "20261202_concurrent"
    store = CaptureStore(exp)
    results: list[int] = []
    errors: list[BaseException] = []
    guard = threading.Lock()

    def worker(i: int) -> None:
        try:
            alloc = store.allocate_capture("data", camera_sn="CFR24070004", captured_at=_utc(2026, 12, 2, 16, 0, i))
            alloc.paths[0].write_bytes(f"F{i}".encode())
            rec = store.append_capture(
                role="data",
                files=alloc.files,
                capture_id=alloc.capture_id,
                seq=alloc.seq,
                captured_at=alloc.captured_at_utc,
                camera_sn="CFR24070004",
            )
            with guard:
                results.append(rec["seq"])
        except BaseException as exc:
            with guard:
                errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert sorted(results) == list(range(1, 13))
    lines = [json.loads(ln) for ln in store.manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 12


def test_add_capture_store_args() -> None:
    parser = argparse.ArgumentParser()
    add_capture_store_args(parser)
    ns = parser.parse_args(["--experiment-dir", "D:/20261202_test", "--capture-role", "white", "--capture-tag", "M3", "--capture-note", "open"])
    assert ns.experiment_dir == "D:/20261202_test"
    assert ns.capture_role == "white"
    assert ns.capture_tag == "M3"
    assert ns.capture_note == "open"


def test_process_reservation_cleanup_and_abrupt_exit(tmp_path: Path) -> None:
    # Also exercise the deployed flat folder with no site-packages or SDK.
    from lf_common import capture_store

    shutil.copy2(capture_store.__file__, tmp_path / "capture_store.py")
    child = """
import os, sys
from capture_store import CaptureStore, parse_utc
s = CaptureStore("topic")
a = s.allocate_capture("data", captured_at=parse_utc("2026-12-02T12:00:00Z"))
print(a.seq, flush=True)
sys.stdin.readline()
with s._locked():
    print("locked", flush=True)
    sys.stdin.readline()
    os._exit(7)
"""
    exp = tmp_path / "topic"
    with subprocess.Popen([sys.executable, "-S", "-u", "-c", child], cwd=tmp_path,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            assert proc.stdout.readline().strip() == "1"
            other = CaptureStore(exp, lock_timeout_s=0.1)
            a = other.allocate_capture("data", captured_at=_utc(2026, 12, 2, 12, 0))
            assert a.seq == 2
            assert not other.cleanup_if_empty()
            proc.stdin.write("\n")
            proc.stdin.flush()
            assert proc.stdout.readline().strip() == "locked"
            with pytest.raises(TimeoutError):
                other.allocate_capture("data")
            proc.stdin.write("\n")
            proc.stdin.flush()
            assert proc.wait(timeout=10) == 7
        finally:
            if proc.poll() is None:
                proc.kill()
    # Restart skips the dead writer's uncommitted reservation.
    assert CaptureStore(exp).allocate_capture("dark").seq == 2


def test_cleanup_during_thread_write(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path / "topic")
    ready, resume = threading.Event(), threading.Event()

    def write():
        a = store.allocate_capture("data")
        ready.set()
        assert resume.wait(10)
        a.paths[0].write_bytes(b"frame")
        store.append_capture(role=a.role, captured_at=a.captured_at_utc, seq=a.seq,
                             capture_id=a.capture_id, files=a.files)

    worker = threading.Thread(target=write)
    worker.start()
    try:
        assert ready.wait(10)
        assert not store.cleanup_if_empty()
    finally:
        resume.set()
        worker.join(10)
    assert len(store.iter_captures()) == 1


@pytest.mark.parametrize("suffix", [b'{"detail":"\xe6', b'{"broken":', b""])
def test_resumes_after_torn_record_or_missing_newline(tmp_path: Path, suffix: bytes) -> None:
    store = CaptureStore(tmp_path / "topic")
    old = store.append_event("note", "中文\u2028保留", mirror_notes=False)
    good = store.manifest_path.read_bytes()
    store.manifest_path.write_bytes(good + suffix if suffix else good.rstrip(b"\n"))
    assert store.read_records(strict=False) == [old]
    new = store.append_capture(role="data", files=["old.tif"], verify_files_exist=False)
    assert store.read_records() == [old, new]
    bad = good + b"{broken}\n"
    store.manifest_path.write_bytes(bad)
    with pytest.raises(ValueError, match="Corrupted JSONL"):
        store.append_event("note", "stop")
    assert store.manifest_path.read_bytes() == bad


@pytest.mark.parametrize("name", ["CAPTURES.JSONL", "captures.jsonl.", "name.reserve",
                                  "NUL.tif", "con", "f:tif", "x*yes", "name "])
def test_windows_aliases_rejected_on_all_platforms(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError):
        CaptureStore(tmp_path).append_capture(role="dark", files=[name], verify_files_exist=False)


def test_raw_directory_link_refused(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path / "topic")
    store.experiment_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(store.raw_dir), str(outside)], check=True)
    else:
        store.raw_dir.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="Linked"):
        store.allocate_capture("data")
    with pytest.raises(ValueError, match="Linked"):
        store.cleanup_if_empty()
    assert list(outside.iterdir()) == []


def test_explicit_seq_and_case_collisions(tmp_path: Path) -> None:
    s = CaptureStore(tmp_path / "topic")
    a = s.allocate_capture("data")
    with pytest.raises(ValueError, match="reserved"):
        s.append_capture(role="data", seq=a.seq, capture_id="other", files=["f.tif"], verify_files_exist=False)
    rec = s.append_capture(role="data", files=["a.tif"], verify_files_exist=False)
    assert rec["seq"] == a.seq + 1
    with pytest.raises(ValueError, match="Duplicate seq"):
        s.append_capture(role="dark", seq=rec["seq"], files=["b.tif"], verify_files_exist=False)
    with pytest.raises(ValueError, match="already belongs"):
        s.append_capture(role="dark", files=["A.TIF"], verify_files_exist=False)
    with pytest.raises(ValueError, match="Duplicate"):
        s.allocate_capture("data", parts=[("lf", ".tif"), ("LF", ".tif")])


def test_matching_time_ties_and_out_of_order_writes(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path / "topic")
    t0 = _utc(2026, 12, 2, 10, 0)
    hw = dict(camera_sn="CFR24070002", exp_ms=10, gain_db=0, black_level=80, pixel_format="Mono12")

    def capture(role, filename, at, **updates):
        return store.append_capture(role=role, files=[filename], captured_at=at, verify_files_exist=False,
                                    **(hw | updates))

    target = capture("data", "target.tif", t0 + timedelta(microseconds=500))
    ref = capture("dark", "dark.tif", t0)
    store.append_event("hardware_change", "other body", camera_sn="CFR24070004", at=t0)
    assert store.find_matching_ref(target, "dark").dt_s == pytest.approx(.0005)
    store.append_event("hardware_change", "after dark", camera_sn=hw["camera_sn"], at=t0)
    assert store.find_matching_ref(target, "dark") is None
    assert store.find_matching_ref(target, "dark", allow_across_hardware_change=True).crossed_hardware_change
    replacement = capture("dark", "replacement.tif", t0)
    assert store.find_matching_ref(target, "dark").ref["capture_id"] == replacement["capture_id"]
    tagged = capture("dark", "covered.tif", t0, tag="covered")
    assert store.find_matching_ref(target, "dark", ref_tag="covered").ref["capture_id"] == tagged["capture_id"]
    assert store.find_matching_ref(target, "dark", ref_tag="bare") is None
    # An external target at the exact event timestamp has no tie-break row.
    external = dict(ref, capture_id="external")
    assert store.find_matching_ref(external, "dark") is None
    for role in ("white", "dark"):
        capture(role, role + "_unknown.tif", t0, camera_sn=None, gain_db=None)
        unknown = capture("data", role + "_target.tif", t0, camera_sn=None, gain_db=None)
        assert store.find_matching_ref(unknown, role) is None


def test_legacy_path_index_and_station_views_dual_source(tmp_path: Path) -> None:
    from lf_common.capture_store import (
        iter_station_views,
        resolve_station_view,
        resolve_topic_asset,
    )

    topic = tmp_path / "20261130_dual_board2"
    store = CaptureStore(topic)
    t0 = _utc(2026, 11, 30, 14, 0)

    # Simulate two merged legacy sources that share station name s001
    for cam_sn, cam_tag, src, bkt in (
        ("CFR24070004", "m13", "20261130/board2_m13", "m13_quad"),
        ("CFR24070002", "m9", "20261130/board2_m9", "m9_quad"),
    ):
        alloc = store.allocate_capture("data", camera_sn=cam_sn, parts=[("lf_raw", ".tif"), ("meta", ".json")], captured_at=t0)
        store.raw_dir.mkdir(parents=True, exist_ok=True)
        f_tif, f_meta = alloc.paths
        f_tif.write_bytes(b"TIF-" + cam_tag.encode())
        f_meta.write_text(json.dumps({"station": "s001", "cam": cam_tag}), encoding="utf-8")
        # Companion derived array under analysis/<bucket>/s001/
        ana_mean = store.analysis_dir / bkt / "s001" / "lf_raw_mean_f32.npy"
        ana_mean.parent.mkdir(parents=True, exist_ok=True)
        ana_mean.write_bytes(b"NPY-" + cam_tag.encode())
        store.append_capture(
            role="data",
            files=[f_tif.name, f_meta.name],
            capture_id=alloc.capture_id,
            seq=alloc.seq,
            captured_at=t0,
            camera_sn=cam_sn,
            extra={
                "legacy_source": src,
                "legacy_bucket": bkt,
                "legacy_files": {
                    f_tif.name: {"legacy_source": src, "legacy_rel_path": "s001/lf_raw.tif", "size_bytes": 7},
                    f_meta.name: {"legacy_source": src, "legacy_rel_path": "s001/meta.json", "size_bytes": 30},
                },
            },
        )

    # Filtered index returns clean relative keys including companion derived .npy
    idx_m13 = store.build_legacy_path_index(legacy_source="20261130/board2_m13")
    assert set(idx_m13) == {"s001/lf_raw.tif", "s001/meta.json", "s001/lf_raw_mean_f32.npy"}
    assert idx_m13["s001/lf_raw.tif"].read_bytes() == b"TIF-m13"
    assert idx_m13["s001/lf_raw_mean_f32.npy"].read_bytes() == b"NPY-m13"

    # Unfiltered index across colliding sources prefixes with legacy_source to avoid clobbering
    idx_all = store.build_legacy_path_index()
    assert "20261130/board2_m13/s001/lf_raw.tif" in idx_all
    assert "20261130/board2_m9/s001/lf_raw.tif" in idx_all

    # iter_station_views works on migrated topic dirs AND legacy folders
    sts_m9 = iter_station_views(topic, camera_sn="CFR24070002")
    assert len(sts_m9) == 1
    assert sts_m9[0].name == "s001"
    assert sts_m9[0].has("lf_raw.tif") and sts_m9[0].has("lf_raw_mean_f32.npy")
    assert sts_m9[0].load_meta()["cam"] == "m9"
    assert len(sts_m9[0].glob("lf_raw*.tif")) == 1

    st_res = resolve_station_view(topic, "s001", legacy_source="m13_quad")
    assert st_res is not None and st_res.load_meta()["cam"] == "m13"
    assert resolve_station_view(topic, "s001") is None
    assert resolve_station_view(topic, "missing/s001", legacy_source="m13_quad") is None
    with pytest.raises(ValueError):
        resolve_station_view(tmp_path, "../outside")

    # Legacy folder mode
    legacy_root = tmp_path / "legacy_sess"
    (legacy_root / "ST01").mkdir(parents=True)
    (legacy_root / "ST01" / "lf_raw.tif").write_bytes(b"LEG")
    (legacy_root / "ST01" / "meta.json").write_text('{"note": "ok"}', encoding="utf-8")
    leg_views = iter_station_views(legacy_root)
    assert len(leg_views) == 1 and leg_views[0].name == "ST01" and leg_views[0].load_meta()["note"] == "ok"

    # resolve_topic_asset picks first existing path
    hit = resolve_topic_asset(tmp_path / "missing.npy", legacy_root / "ST01" / "lf_raw.tif")
    assert hit == legacy_root / "ST01" / "lf_raw.tif"


def test_migrated_tool_consumers_read_topic_layout(tmp_path: Path) -> None:
    import sys

    tools_dir = Path(__file__).resolve().parents[1] / "scripts" / "tools"
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))

    import capture_dark_and_leak_check as cdl
    import extract_100m_radial_esf as esf

    # 1. capture_dark_and_leak_check.find_white_reference on migrated dual white topic
    w_topic = tmp_path / "20261130_dual_white_matrix"
    ws = CaptureStore(w_topic)
    t0 = _utc(2026, 11, 30, 18, 0)
    for sn, z, f in (("CFR24070004", 33738, 32650), ("CFR24070002", 23900, 32800), ("CFR24070002", 26000, 34000)):
        al = ws.allocate_capture("white", camera_sn=sn, parts=[("frame_00", ".tiff")], captured_at=t0)
        ws.raw_dir.mkdir(parents=True, exist_ok=True)
        al.paths[0].write_bytes(b"W")
        ws.append_capture(
            role="white",
            files=[al.paths[0].name],
            capture_id=al.capture_id,
            seq=al.seq,
            captured_at=t0,
            camera_sn=sn,
            zoom_pos=z,
            focus_pos=f,
        )
    picked = cdl.find_white_reference(w_topic, 23910, 32810, camera_sn="CFR24070002")
    assert picked is not None and "_m9_" in picked.name and picked.is_file()
    assert cdl.find_white_reference(w_topic, 23910, 32810, camera_sn="MAE26070011") is None

    # 2. extract_100m_radial_esf._resolve_manifest_station remaps legacy 20261127 path to migrated topic dir
    t_topic = tmp_path / "20261127_m13_4f_100m"
    ts = CaptureStore(t_topic)
    al2 = ts.allocate_capture("data", camera_sn="CFR24070004", parts=[("lf_raw", ".tif")], captured_at=t0)
    ts.raw_dir.mkdir(parents=True, exist_ok=True)
    al2.paths[0].write_bytes(b"RAW")
    ts.append_capture(
        role="data",
        files=[al2.paths[0].name],
        capture_id=al2.capture_id,
        seq=al2.seq,
        captured_at=t0,
        camera_sn="CFR24070004",
        extra={
            "legacy_source": "20261127/lf_lidar_4f_100m",
            "legacy_bucket": "lf_lidar_4f_100m",
            "legacy_files": {
                al2.paths[0].name: {
                    "legacy_source": "20261127/lf_lidar_4f_100m",
                    "legacy_rel_path": "ST01/lf_raw.tif",
                    "size_bytes": 3,
                }
            },
        },
    )
    legacy_manifest_entry = {"id": "ST01", "dir": str(tmp_path / "20261127" / "lf_lidar_4f_100m" / "ST01")}
    resolved = esf._resolve_manifest_station(legacy_manifest_entry)
    assert resolved is not None and resolved.has("lf_raw.tif")
    assert resolved.file("lf_raw.tif").read_bytes() == b"RAW"


def test_provisional_timestamp_requires_opt_in_for_time_matching(tmp_path):
    s = CaptureStore(tmp_path / "topic")
    hw = dict(camera_sn="CFR24070002", exp_ms=20, gain_db=0, black_level=80, pixel_format="Mono12")
    target = s.append_capture(role="data", files=["target.tif"], verify_files_exist=False, **hw)
    ref = s.append_capture(role="dark", files=["dark.tif"], verify_files_exist=False,
                           extra={"time_uncertain": True}, **hw)
    assert s.find_matching_ref(target, "dark") is None
    assert s.find_matching_ref(target, "dark", allow_uncertain_time=True).ref["capture_id"] == ref["capture_id"]
    s.append_capture(role="dark", files=["verified.tif"], verify_files_exist=False, **hw)
    assert s.find_matching_ref(dict(target, extra={"time_uncertain": True}), "dark") is None


def test_b1_migrated_record_reload_numbering_and_undo(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/tools"))
    from b1_9x9_ranging_viewer import B1RangingApp

    store = CaptureStore(tmp_path / "topic")
    cap = store.append_capture(role="data", files=["frame.tiff"], verify_files_exist=False, extra={
        "legacy_source": "old/b1", "legacy_bucket": "b1_campaign",
        "legacy_files": {"frame.tiff": {"legacy_rel_path": "pos_059/lf_00.tiff"}},
    })
    folder = store.analysis_dir / "b1_campaign"
    folder.mkdir(parents=True)
    history = folder / "records.json"
    history.write_text('[{"id":"pos_059"}]', encoding="utf-8")
    app = B1RangingApp.__new__(B1RangingApp)
    app.out_dir = store.experiment_dir
    app.records = []
    app.cap_lock, app.lock = threading.Lock(), threading.Lock()
    app._load_existing_records()
    assert app.records == [{"id": "pos_059"}] and app._next_station_id() == "pos_060"
    assert app.undo_last()["ok"]
    assert store.iter_captures() == []
    assert store.iter_captures(include_invalid=True)[0]["capture_id"] == cap["capture_id"]
    app._load_existing_records()
    assert app.records == [] and app._next_station_id() == "pos_060"
    assert json.loads(history.read_text()) == [{"id": "pos_059"}]
