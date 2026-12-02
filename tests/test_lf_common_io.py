"""Unit tests for lf_common.io."""

from __future__ import annotations

import hashlib
import os
import pathlib
import struct
import threading

import cv2
import numpy as np
import pytest

from lf_common.io import (
    compute_exact_u16_stats,
    compute_u8_raw_stats,
    compute_u16_histogram_stats,
    macro_upright,
    write_capture_note,
    write_json_atomic,
    write_tiff_u16,
    write_tiff_u16_atomic,
)


def test_write_tiff_u16_atomic_10tag_256offset_le_and_sha256(tmp_path: pathlib.Path):
    arr = np.array(
        [
            [0, 1, 2048, 4095],
            [10, 500, 4090, 65535],
            [123, 456, 789, 1024],
        ],
        dtype=np.uint16,
    )
    out_path = tmp_path / "sub" / "frame.tif"
    total_bytes, sha_hex = write_tiff_u16_atomic(out_path, arr, compute_sha256=True)

    raw_file = out_path.read_bytes()
    assert total_bytes == len(raw_file) == 256 + arr.size * 2
    assert sha_hex == hashlib.sha256(raw_file).hexdigest()

    magic, ver, ifd_off = struct.unpack_from("<2sHI", raw_file, 0)
    assert (magic, ver, ifd_off) == (b"II", 42, 8)
    (num_tags,) = struct.unpack_from("<H", raw_file, ifd_off)
    assert num_tags == 10

    tags = []
    pos = ifd_off + 2
    for _ in range(num_tags):
        tag, typ, cnt, val = struct.unpack_from("<HHII", raw_file, pos)
        if typ == 3:
            val = struct.unpack_from("<H", raw_file, pos + 8)[0]
        tags.append((tag, typ, cnt, val))
        pos += 12
    (next_ifd,) = struct.unpack_from("<I", raw_file, pos)
    assert next_ifd == 0
    assert raw_file[pos + 4 : 256] == b"\x00" * (256 - (pos + 4))

    assert tags == [
        (256, 4, 1, 4),
        (257, 4, 1, 3),
        (258, 3, 1, 16),
        (259, 3, 1, 1),
        (262, 3, 1, 1),
        (273, 4, 1, 256),
        (277, 3, 1, 1),
        (278, 4, 1, 3),
        (279, 4, 1, arr.size * 2),
        (339, 3, 1, 1),
    ]

    decoded = np.frombuffer(raw_file[256:], dtype="<u2").reshape(arr.shape)
    assert np.array_equal(decoded, arr)

    cv_img = cv2.imread(str(out_path), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(cv_img, arr)

    out_no_hash = tmp_path / "no_hash.tif"
    nbytes2, sha2 = write_tiff_u16_atomic(out_no_hash, arr, compute_sha256=False)
    assert sha2 is None
    assert nbytes2 == total_bytes
    assert write_tiff_u16(tmp_path / "compat.tif", arr) == total_bytes


def test_write_tiff_u16_atomic_preserves_existing_and_cleans_tmp_on_error(tmp_path: pathlib.Path, monkeypatch):
    target = tmp_path / "existing.tif"
    arr_orig = np.full((4, 5), 111, dtype=np.uint16)
    write_tiff_u16_atomic(target, arr_orig)
    orig_bytes = target.read_bytes()

    def boom_replace(src, dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", boom_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        write_tiff_u16_atomic(target, np.full((4, 5), 999, dtype=np.uint16))

    assert target.read_bytes() == orig_bytes
    assert [p.name for p in tmp_path.iterdir()] == ["existing.tif"]


def test_write_tiff_u16_atomic_concurrent_writes(tmp_path: pathlib.Path):
    target = tmp_path / "shared.tif"
    errors: list[BaseException] = []
    barrier = threading.Barrier(6)

    def worker(idx: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            arr = np.full((16, 16), 100 + idx, dtype=np.uint16)
            write_tiff_u16_atomic(target, arr)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert not errors
    assert [p.name for p in tmp_path.iterdir()] == ["shared.tif"]
    final_img = cv2.imread(str(target), cv2.IMREAD_UNCHANGED)
    assert final_img.shape == (16, 16)
    assert len(np.unique(final_img)) == 1
    assert 100 <= int(final_img[0, 0]) <= 105


def test_write_json_atomic_rejects_nan_and_cleans_tmp(tmp_path: pathlib.Path, monkeypatch):
    target = tmp_path / "state.json"
    write_json_atomic(target, {"ok": True, "val": 1})
    assert target.read_text(encoding="utf-8")

    with pytest.raises(ValueError):
        write_json_atomic(target, {"bad": float("nan")})
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]

    def boom_replace(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", boom_replace)
    with pytest.raises(OSError, match="replace failed"):
        write_json_atomic(target, {"ok": False})
    assert '"ok": true' in target.read_text(encoding="utf-8")
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]


def test_compute_u16_histogram_stats_thresholds_aliases_and_overflow():
    arr = np.array([0, 0, 80, 1000, 2000, 4089, 4090, 4094, 4095, 4095], dtype=np.uint16)

    st_mono12 = compute_exact_u16_stats(arr, sat_threshold=4090, include_full_aliases=False)
    assert st_mono12["min_adu"] == 0
    assert st_mono12["max_adu"] == 4095
    assert st_mono12["zero_cnt"] == 2
    assert st_mono12["sat_cnt"] == 4
    assert st_mono12["sat_pct"] == 40.0
    assert st_mono12["mean_adu"] == round(float(arr.mean()), 2)
    assert "sat_pct_full" not in st_mono12

    st_board = compute_u16_histogram_stats(arr, sat_threshold=4095, include_full_aliases=True)
    assert st_board["sat_cnt"] == 2
    assert st_board["sat_pct_full"] == 20.0
    assert st_board["max_adu_full"] == 4095
    assert st_board["p99_adu_full"] == st_board["p99_adu"]
    assert st_board["mean_adu_full"] == st_board["mean_adu"]

    # Legacy >4095 overflow handling
    overflow = np.array([10, 20, 4095, 5000, 6000], dtype=np.uint16)
    st_ov_legacy = compute_u16_histogram_stats(overflow, clip_to_4095=True)
    st_ov_exact = compute_u16_histogram_stats(overflow, clip_to_4095=False)
    assert st_ov_legacy["max_adu"] == 6000
    assert st_ov_legacy["mean_adu"] == round(float(overflow.mean()), 2)
    assert st_ov_legacy["sat_cnt"] == 3
    assert st_ov_exact["max_adu"] == 6000
    assert st_ov_exact["mean_adu"] == round(float(overflow.mean()), 2)

    empty = compute_u16_histogram_stats(np.empty((0, 0), dtype=np.uint16), include_full_aliases=True)
    assert empty["max_adu_full"] == 0 and empty["zero_cnt"] == 0


def test_compute_u8_raw_stats_mer3():
    arr = np.array([[0, 10, 254, 255], [100, 100, 100, 255]], dtype=np.uint8)
    st = compute_u8_raw_stats(arr)
    assert st["min_dn"] == 0
    assert st["max_dn"] == 255
    assert st["at_zero_fraction"] == pytest.approx(1 / 8)
    assert st["at_254_255_fraction"] == pytest.approx(3 / 8)
    assert st["mean_dn"] == pytest.approx(float(arr.mean()))


def test_macro_upright_crops_remainder_before_mean_and_flips_last():
    # Shape (29, 41) with p=13 -> valid area is (26, 39) -> (2, 3) blocks.
    # Put huge sentinel values in the bottom 3 rows and right 2 cols; they MUST be cropped out.
    arr = np.zeros((29, 41), dtype=np.uint16)
    arr[0:13, 0:13] = 10
    arr[0:13, 13:26] = 20
    arr[0:13, 26:39] = 30
    arr[13:26, 0:13] = 40
    arr[13:26, 13:26] = 50
    arr[13:26, 26:39] = 60
    arr[26:, :] = 9999
    arr[:, 39:] = 9999

    no_flip = macro_upright(arr, p=13, flip180=False)
    assert no_flip.shape == (2, 3)
    assert np.allclose(no_flip, [[10, 20, 30], [40, 50, 60]])

    flipped = macro_upright(arr, p=13, flip180=True)
    assert flipped.shape == (2, 3)
    assert np.allclose(flipped, [[60, 50, 40], [30, 20, 10]])


def test_write_capture_note_fields_and_black_level_distinction(tmp_path: pathlib.Path):
    note_p = tmp_path / "capture_note.txt"
    write_capture_note(
        note_p,
        session="test_sess",
        camera_model="MARS-6500-18GTM-TF",
        camera_sn="CFR24070004",
        pixel_format="Mono12",
        resolution="9344x7000",
        exposure_ms=20.0,
        gain_db=0.0,
        black_level_sdk_units=80.0,
        measured_dark_mean_dn=None,
        aperture_note="F2.8 locked open",
        power_on_duration_s=125.0,
        lens_mla_moved="unchanged",
        extra_lines=["ExtraNote: ok"],
    )
    txt = note_p.read_text(encoding="utf-8")
    assert "80.00 SDK units (requested setting, NOT measured dark DN)" in txt
    assert "MeasuredDarkMean: not measured" in txt
    assert "20.000 ms" in txt
    assert "0.00 dB" in txt
    assert "F2.8 locked open" in txt
    assert "125.0 s" in txt
    assert "LensAndMLAState: unchanged" in txt
    assert "ExtraNote: ok" in txt
