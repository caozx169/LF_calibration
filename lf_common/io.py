"""Capture-time atomic I/O, exact histogram statistics, and macro-pixel helpers."""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import pathlib
import struct
import threading
import uuid
from typing import Any, Callable, Sequence

import numpy as np


def _unique_tmp_path(dest: pathlib.Path) -> pathlib.Path:
    token = f"{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}"
    return dest.parent / f".{dest.name}.tmp.{token}"


def _atomic_replace(tmp_path: pathlib.Path, dest: pathlib.Path) -> None:
    if os.name != "nt":
        os.replace(tmp_path, dest)
        return
    import time

    for attempt in range(8):
        try:
            os.replace(tmp_path, dest)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.005 * (attempt + 1))


def write_tiff_u16_atomic(
    path: str | os.PathLike[str],
    arr: np.ndarray,
    *,
    compute_sha256: bool = True,
) -> tuple[int, str | None]:
    """Atomically write an uncompressed 16-bit little-endian grayscale TIFF.

    Uses a 10-tag IFD with a fixed 256-byte header/IFD offset matching the
    established calibration viewers, fsyncs a unique same-directory temporary
    file, and replaces the destination via ``os.replace``.
    """
    dest = pathlib.Path(path)
    arr_np = np.asarray(arr)
    if arr_np.ndim != 2:
        raise ValueError(f"Expected 2D grayscale array for TIFF write, got shape {arr_np.shape}")
    arr16 = np.ascontiguousarray(arr_np, dtype="<u2")
    h, w = arr16.shape
    raw_view = memoryview(arr16).cast("B")
    nbytes = len(raw_view)
    data_offset = 256
    entries = [
        (256, 4, 1, w),
        (257, 4, 1, h),
        (258, 3, 1, 16),
        (259, 3, 1, 1),
        (262, 3, 1, 1),
        (273, 4, 1, data_offset),
        (277, 3, 1, 1),
        (278, 4, 1, h),
        (279, 4, 1, nbytes),
        (339, 3, 1, 1),
    ]
    buf = bytearray()
    buf += struct.pack("<2sHI", b"II", 42, 8)
    buf += struct.pack("<H", len(entries))
    for tag, typ, cnt, val in entries:
        if typ == 3:
            buf += struct.pack("<HHIHH", tag, typ, cnt, val, 0)
        else:
            buf += struct.pack("<HHII", tag, typ, cnt, val)
    buf += struct.pack("<I", 0)
    buf += b"\x00" * (data_offset - len(buf))

    sha256_hex: str | None = None
    if compute_sha256:
        hasher = hashlib.sha256()
        hasher.update(buf)
        hasher.update(raw_view)
        sha256_hex = hasher.hexdigest()

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _unique_tmp_path(dest)
    try:
        with open(tmp_path, "wb") as f:
            f.write(buf)
            f.write(raw_view)
            f.flush()
            os.fsync(f.fileno())
        _atomic_replace(tmp_path, dest)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return data_offset + nbytes, sha256_hex


def write_tiff_u16(path: str | os.PathLike[str], arr: np.ndarray) -> int:
    """Write uncompressed 16-bit LE grayscale TIFF atomically and return byte count."""
    nbytes, _ = write_tiff_u16_atomic(path, arr, compute_sha256=False)
    return nbytes


def write_json_atomic(
    path: str | os.PathLike[str],
    obj: Any,
    *,
    allow_nan: bool = False,
    indent: int | None = 2,
    default: Callable[[Any], Any] | None = None,
) -> None:
    """Atomically write JSON to ``path`` using a unique same-directory temp file."""
    dest = pathlib.Path(path)
    text = json.dumps(obj, indent=indent, ensure_ascii=False, allow_nan=allow_nan, default=default)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _unique_tmp_path(dest)
    try:
        with open(tmp_path, "wb") as f:
            f.write(text.encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        _atomic_replace(tmp_path, dest)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def compute_u16_histogram_stats(
    arr: np.ndarray,
    *,
    sat_threshold: int = 4090,
    include_full_aliases: bool = False,
    clip_to_4095: bool = True,
    include_p999: bool = False,
    include_dual_sat: bool = False,
) -> dict[str, Any]:
    """Compute exact full-frame uint16 / Mono12 statistics via ``np.bincount``.

    Preserves caller threshold conventions (``>=4090`` for Mono12 live/timeseries,
    ``>=4095`` for board ROI / white matrix) and optional ``*_full`` aliases for
    ``lf_lidar_viewer`` / ``fov_lidar_viewer``.
    """
    arr_np = np.asarray(arr)
    if arr_np.size == 0:
        out: dict[str, Any] = {
            "min_adu": 0,
            "mean_adu": 0.0,
            "p01_adu": 0,
            "p50_adu": 0,
            "p99_adu": 0,
            "p995_adu": 0,
            "max_adu": 0,
            "sat_cnt": 0,
            "sat_pct": 0.0,
            "zero_cnt": 0,
        }
        if include_p999:
            out["p999_adu"] = 0
        if include_dual_sat:
            out["sat4090_cnt"] = 0
            out["sat4095_cnt"] = 0
        if include_full_aliases:
            out.update(
                {
                    "sat_pct_full": 0.0,
                    "p99_adu_full": 0,
                    "max_adu_full": 0,
                    "mean_adu_full": 0.0,
                }
            )
        return out

    total = int(arr_np.size)
    min_val = int(arr_np.min())
    max_val = int(arr_np.max())
    sat_cnt = int(np.count_nonzero(arr_np >= int(sat_threshold)))
    zero_cnt = int(np.count_nonzero(arr_np == 0))

    is_int = np.issubdtype(arr_np.dtype, np.integer)
    if is_int and min_val >= 0 and max_val <= 4095:
        hist = np.bincount(arr_np.ravel(), minlength=4096)
        csum = np.cumsum(hist)
        p01 = int(np.searchsorted(csum, int(math.ceil(0.01 * total))))
        p50 = int(np.searchsorted(csum, int(math.ceil(0.50 * total))))
        p99 = int(np.searchsorted(csum, int(math.ceil(0.99 * total))))
        p995 = int(np.searchsorted(csum, int(math.ceil(0.995 * total))))
        p999 = int(np.searchsorted(csum, int(math.ceil(0.999 * total)))) if include_p999 else 0
        mean_v = float(np.dot(hist.astype(np.float64), np.arange(4096, dtype=np.float64)) / total)
    elif not clip_to_4095 and is_int and min_val >= 0 and max_val <= 65535:
        hist = np.bincount(arr_np.ravel(), minlength=max_val + 1)
        csum = np.cumsum(hist)
        p01 = int(np.searchsorted(csum, int(math.ceil(0.01 * total))))
        p50 = int(np.searchsorted(csum, int(math.ceil(0.50 * total))))
        p99 = int(np.searchsorted(csum, int(math.ceil(0.99 * total))))
        p995 = int(np.searchsorted(csum, int(math.ceil(0.995 * total))))
        p999 = int(np.searchsorted(csum, int(math.ceil(0.999 * total)))) if include_p999 else 0
        mean_v = float(np.dot(hist.astype(np.float64), np.arange(max_val + 1, dtype=np.float64)) / total)
    else:
        pcts = [1, 50, 99, 99.5] + ([99.9] if include_p999 else [])
        vals = [int(x) for x in np.percentile(arr_np, pcts)]
        p01, p50, p99, p995 = vals[:4]
        p999 = vals[4] if include_p999 else 0
        mean_v = float(arr_np.mean())

    sat_pct = round(100.0 * sat_cnt / total, 5)
    mean_rounded = round(mean_v, 2)
    out = {
        "min_adu": min_val,
        "mean_adu": mean_rounded,
        "p01_adu": p01,
        "p50_adu": p50,
        "p99_adu": p99,
        "p995_adu": p995,
        "max_adu": max_val,
        "sat_cnt": sat_cnt,
        "sat_pct": sat_pct,
        "zero_cnt": zero_cnt,
    }
    if include_p999:
        out["p999_adu"] = p999
    if include_dual_sat:
        out["sat4090_cnt"] = int(np.count_nonzero(arr_np >= 4090))
        out["sat4095_cnt"] = int(np.count_nonzero(arr_np >= 4095))
    if include_full_aliases:
        out.update(
            {
                "sat_pct_full": sat_pct,
                "p99_adu_full": p99,
                "max_adu_full": max_val,
                "mean_adu_full": mean_rounded,
            }
        )
    return out


def compute_exact_u16_stats(
    arr: np.ndarray,
    *,
    sat_threshold: int = 4090,
    include_full_aliases: bool = False,
    clip_to_4095: bool = True,
    include_p999: bool = False,
    include_dual_sat: bool = False,
) -> dict[str, Any]:
    """Convenience wrapper around :func:`compute_u16_histogram_stats`."""
    return compute_u16_histogram_stats(
        arr,
        sat_threshold=sat_threshold,
        include_full_aliases=include_full_aliases,
        clip_to_4095=clip_to_4095,
        include_p999=include_p999,
        include_dual_sat=include_dual_sat,
    )


def compute_u8_raw_stats(raw: np.ndarray) -> dict[str, Any]:
    """Exact 8-bit RAW histogram statistics matching MER3 capture contracts."""
    arr_np = np.asarray(raw)
    if arr_np.size == 0:
        return {
            "mean_dn": 0.0,
            "p01_p50_p99_p999_dn": [0, 0, 0, 0],
            "min_dn": 0,
            "max_dn": 0,
            "at_zero_fraction": 0.0,
            "at_254_255_fraction": 0.0,
        }
    raw_u8 = np.ascontiguousarray(arr_np, dtype=np.uint8)
    hist = np.bincount(raw_u8.ravel(), minlength=256)
    cdf = hist.cumsum()
    total = int(raw_u8.size)
    percentiles = [int(np.searchsorted(cdf, p * total)) for p in (0.01, 0.5, 0.99, 0.999)]
    return {
        "mean_dn": float(np.dot(np.arange(256, dtype=np.float64), hist) / total),
        "p01_p50_p99_p999_dn": percentiles,
        "min_dn": int(raw_u8.min()),
        "max_dn": int(raw_u8.max()),
        "at_zero_fraction": float(hist[0] / total),
        "at_254_255_fraction": float((hist[254] + hist[255]) / total),
    }


def macro_upright(arr: np.ndarray, p: int = 13, flip180: bool = True) -> np.ndarray:
    """Compute upright macro-pixel block mean image.

    Order of operations:
      1. Crop bottom/right remainder so height and width are integer multiples of ``p``.
      2. Average each ``p x p`` block.
      3. Apply 180-degree rotation last when ``flip180=True``.
    """
    arr_np = np.asarray(arr)
    if arr_np.ndim != 2:
        raise ValueError(f"macro_upright expects 2D array, got shape {arr_np.shape}")
    block = int(p)
    if block < 1:
        raise ValueError(f"macro_upright block size p must be >= 1, got {p}")
    h = (arr_np.shape[0] // block) * block
    w = (arr_np.shape[1] // block) * block
    if h == 0 or w == 0:
        raise ValueError(f"Array shape {arr_np.shape} is smaller than block size {block}")
    macro = arr_np[:h, :w].reshape(h // block, block, w // block, block).mean(axis=(1, 3))
    return macro[::-1, ::-1].copy() if flip180 else macro


def write_capture_note(
    path: str | os.PathLike[str],
    *,
    session: str = "",
    camera_model: str = "",
    camera_sn: str = "",
    pixel_format: str = "",
    resolution: str = "",
    exposure_ms: float | None = None,
    gain_db: float | None = None,
    black_level_sdk_units: float | None = None,
    measured_dark_mean_dn: float | str | None = None,
    aperture_note: str = "",
    power_on_duration_s: float | None = None,
    power_on_utc: str | None = None,
    lens_mla_moved: str = "unchanged",
    extra_lines: Sequence[str] | None = None,
    timestamp_local: str | None = None,
) -> pathlib.Path:
    """Atomically write ``capture_note.txt`` following ``AGENTS.md`` recording conventions.

    Explicitly separates the requested SDK ``BlackLevel`` setting (in SDK units)
    from any actually measured dark reference mean (in DN).
    """
    dest = pathlib.Path(path)
    ts_str = timestamp_local or datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    exp_str = f"{float(exposure_ms):.3f} ms" if exposure_ms is not None else "unspecified"
    gain_str = f"{float(gain_db):.2f} dB" if gain_db is not None else "unspecified"
    bl_str = (
        f"{float(black_level_sdk_units):.2f} SDK units (requested setting, NOT measured dark DN)"
        if black_level_sdk_units is not None
        else "retained / unspecified (SDK units)"
    )
    if measured_dark_mean_dn is None:
        dark_str = "not measured (no dark frame collected)"
    elif isinstance(measured_dark_mean_dn, (int, float)):
        dark_str = f"{float(measured_dark_mean_dn):.3f} DN"
    else:
        dark_str = str(measured_dark_mean_dn)

    uptime_parts: list[str] = []
    if power_on_duration_s is not None:
        uptime_parts.append(f"{float(power_on_duration_s):.1f} s since stream/connect")
    if power_on_utc:
        uptime_parts.append(f"power_on_utc={power_on_utc}")
    uptime_str = "; ".join(uptime_parts) if uptime_parts else "not recorded"

    lines = [
        f"Session: {session or dest.parent.name}",
        f"Recorded: {ts_str}",
        f"Camera: {camera_model or 'unknown'} (SN: {camera_sn or 'unknown'})"
        + (f", {resolution}" if resolution else "")
        + (f", {pixel_format}" if pixel_format else ""),
        f"Exposure: {exp_str} | Gain: {gain_str}",
        f"BlackLevelSetting: {bl_str}",
        f"MeasuredDarkMean: {dark_str}",
        f"Aperture: {aperture_note or 'unspecified'}",
        f"CameraUptime: {uptime_str}",
        f"LensAndMLAState: {lens_mla_moved}",
    ]
    if extra_lines:
        lines.extend(str(x) for x in extra_lines)

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _unique_tmp_path(dest)
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    try:
        with open(tmp_path, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        _atomic_replace(tmp_path, dest)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dest
