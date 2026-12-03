"""Topic-level flat capture storage and append-only ``captures.jsonl`` timeline.

Implements the session-less experiment data layout documented in
``docs/calibration/data_layout_spec.md``:

    <YYYYMMDD>_<topic>/
      notes.md                 # Human-readable experiment log (synced from events)
      raw/                     # Flat, append-only across any number of Viewer restarts
        captures.jsonl         # Single source of truth: capture / invalidate / event records
        <YYYYMMDDTHHMMSSZ>_<seq>_<role>_<cam>[_<part>].<ext>
      analysis/                # Optional derived metrics, JSONs, plots (not auto-created)
      cache/                   # Optional disposable ROI / .npz caches (not auto-created)

Design invariants:
- No ``session`` subdirectories: restarting a Viewer appends to the same ``raw/``
  directory and ``captures.jsonl`` timeline without overwriting existing files.
- Lazy creation: instantiating :class:`CaptureStore` creates zero directories on
  disk so a Viewer opened and closed with zero captures leaves no empty folders.
- Pure standard library: safe to import in lightweight tools and flat-folder
  deployments without loading ``numpy`` or vendor SDKs.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import dataclasses
from datetime import datetime, timezone
import fnmatch
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import stat
import threading
import time
from typing import Any, Iterator, Mapping, Sequence

SCHEMA_VERSION = 1
LOCK_FILENAME = ".capture_store.lock"
MANIFEST_FILENAME = "captures.jsonl"
NOTES_FILENAME = "notes.md"

# Authoritative in-service hardware serial <-> short filename tag map.
# Must stay synchronized with lf_common.camera.MARS_MLA_SN_MAP and AGENTS.md.
CAMERA_SN_TO_TAG: dict[str, str] = {
    "CFR24070004": "m13",
    "CFR24070002": "m9",
    "MAE26070011": "mer3",
}
CAMERA_TAG_TO_SN: dict[str, str] = {tag: sn for sn, tag in CAMERA_SN_TO_TAG.items()}

VALID_ROLES: frozenset[str] = frozenset({"data", "white", "dark", "anchor", "bringup"})
VALID_EVENT_KINDS: frozenset[str] = frozenset({"power_on", "hardware_change", "move_location", "note"})

_SEQ_PREFIX_RE = re.compile(r"^\d{8}T\d{6}Z_(\d{4,})_")
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_PROCESS_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: dict[str, threading.RLock] = {}


def utc_now() -> datetime:
    """Return timezone-aware current UTC datetime."""
    return datetime.now(timezone.utc)


def format_utc(dt: datetime | None = None) -> str:
    """Format an aware datetime as UTC, preserving available subsecond precision."""
    val = utc_now() if dt is None else dt
    if val.tzinfo is None:
        raise ValueError("captured_at / timestamp must be timezone-aware (use UTC)")
    return val.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_utc(text: str) -> datetime:
    """Parse an ISO-8601 UTC string (with ``Z`` or offset) into UTC datetime."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Invalid UTC timestamp: {text!r}")
    norm = text.strip()
    if norm.endswith("Z"):
        norm = norm[:-1] + "+00:00"
    dt = datetime.fromisoformat(norm)
    if dt.tzinfo is None:
        raise ValueError(f"Timestamp missing timezone info: {text!r}")
    return dt.astimezone(timezone.utc)


def _format_compact_utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        raise ValueError("Timestamp must be timezone-aware")
    return dt.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _sanitize_slug(text: str, *, field_name: str) -> str:
    raw = str(text).strip()
    if not raw:
        raise ValueError(f"{field_name} must not be empty")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-")
    if not cleaned or not _SAFE_TOKEN_RE.match(cleaned):
        raise ValueError(f"Invalid {field_name}: {text!r}")
    return cleaned


def resolve_camera_identity(
    *,
    camera_sn: str | None = None,
    camera_tag: str | None = None,
) -> tuple[str | None, str]:
    """Resolve and cross-validate ``(camera_sn, camera_tag)``.

    Known in-service serials map to ``m13`` / ``m9`` / ``mer3``. If both
    ``camera_sn`` and ``camera_tag`` are provided for a known camera and
    disagree, raises :class:`ValueError` instead of silently mislabeling.
    """
    sn = camera_sn.strip() if isinstance(camera_sn, str) and camera_sn.strip() else None
    tag_in = camera_tag.strip().lower() if isinstance(camera_tag, str) and camera_tag.strip() else None

    if sn is not None and sn in CAMERA_SN_TO_TAG:
        expected_tag = CAMERA_SN_TO_TAG[sn]
        if tag_in is not None and tag_in != expected_tag:
            raise ValueError(
                f"Camera identity mismatch: camera_sn={sn!r} expects camera_tag={expected_tag!r}, got {tag_in!r}"
            )
        return sn, expected_tag

    if tag_in is not None and tag_in in CAMERA_TAG_TO_SN:
        expected_sn = CAMERA_TAG_TO_SN[tag_in]
        if sn is not None and sn != expected_sn:
            raise ValueError(
                f"Camera identity mismatch: camera_tag={tag_in!r} expects camera_sn={expected_sn!r}, got {sn!r}"
            )
        return expected_sn, tag_in

    if tag_in is not None:
        return sn, _sanitize_slug(tag_in, field_name="camera_tag").lower()
    if sn is not None:
        return sn, _sanitize_slug(sn, field_name="camera_sn").lower()
    return None, "cam"


def _validate_raw_filename(name: str) -> str:
    """Validate that a capture file entry is a plain basename inside ``raw/``."""
    if not isinstance(name, str) or not name or "\x00" in name:
        raise ValueError(f"Invalid raw filename: {name!r}")
    if "/" in name or "\\" in name or os.path.splitdrive(name)[0] or ":" in name:
        raise ValueError(f"Raw filename must be a flat basename inside raw/, got: {name!r}")
    if (name.endswith((" ", ".")) or PureWindowsPath(name).is_reserved()
            or any(ord(c) < 32 or c in '<>"|?*' for c in name)):
        raise ValueError(f"Invalid raw filename: {name!r}")
    if name.casefold() in (MANIFEST_FILENAME, LOCK_FILENAME) or name.casefold().endswith(".reserve"):
        raise ValueError(f"Reserved raw filename rejected: {name!r}")
    return name


def _reject_link(path: Path) -> None:
    """Reject symlinks (also dangling ones) and Windows junctions/reparse points."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f"Linked capture path refused: {path}")


def _normalize_ext(ext: str) -> str:
    cleaned = str(ext).strip()
    if not cleaned:
        raise ValueError("File extension must not be empty")
    if not cleaned.startswith("."):
        cleaned = "." + cleaned
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned or "\x00" in cleaned:
        raise ValueError(f"Invalid file extension: {ext!r}")
    return cleaned


def _get_process_lock(lock_path: Path) -> threading.RLock:
    key = os.path.normcase(os.path.abspath(lock_path))
    with _PROCESS_LOCKS_GUARD:
        lock = _PROCESS_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PROCESS_LOCKS[key] = lock
        return lock


def _reset_thread_locks_after_fork() -> None:
    # A child cannot release a Python lock owned by a vanished parent thread.
    global _PROCESS_LOCKS_GUARD, _PROCESS_LOCKS
    _PROCESS_LOCKS_GUARD = threading.Lock()
    _PROCESS_LOCKS = {}


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_thread_locks_after_fork)


def _validate_finite_numbers(obj: Any, *, path: str = "$") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _validate_finite_numbers(v, path=f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _validate_finite_numbers(v, path=f"{path}[{i}]")


def _values_match(a: Any, b: Any, *, float_tol: float = 1e-6) -> bool:
    """An unknown required field provides no evidence of a match."""
    if a is None or b is None:
        return False
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=float_tol)
    return bool(str(a).strip()) and str(a).strip() == str(b).strip()


@dataclasses.dataclass(frozen=True)
class CaptureAllocation:
    """Allocated collision-free capture identifier and target paths in ``raw/``."""

    capture_id: str
    seq: int
    captured_at_utc: str
    role: str
    camera_sn: str | None
    camera_tag: str
    raw_dir: Path
    files: tuple[str, ...]

    def path_for(self, filename: str) -> Path:
        path = self.raw_dir / _validate_raw_filename(filename)
        for component in (self.raw_dir.parent, self.raw_dir, path):
            _reject_link(component)
        return path

    @property
    def paths(self) -> tuple[Path, ...]:
        return tuple(self.path_for(f) for f in self.files)


@dataclasses.dataclass(frozen=True)
class RefMatch:
    """Result of matching a ``white`` or ``dark`` reference to a target capture."""

    ref: dict[str, Any]
    dt_s: float
    d_temp_sensor_c: float | None
    d_temp_mainboard_c: float | None
    crossed_hardware_change: bool
    matched_fields: tuple[str, ...]


class CaptureStore:
    """Append-only, restart-safe capture timeline rooted at one experiment topic.

    Instantiation performs zero filesystem writes. ``raw/`` and
    ``captures.jsonl`` are created lazily on the first write so opening and
    closing a Viewer with zero frames never leaves empty directories behind.
    """

    def __init__(self, experiment_dir: str | os.PathLike[str], *, lock_timeout_s: float = 10.0) -> None:
        self.experiment_dir = Path(os.path.abspath(experiment_dir))
        self.lock_timeout_s = float(lock_timeout_s)
        if not math.isfinite(self.lock_timeout_s) or self.lock_timeout_s < 0:
            raise ValueError("lock_timeout_s must be finite and nonnegative")
        self._reservations: dict[Path, threading.Thread] = {}
        self._owner_pid = os.getpid()

    @property
    def raw_dir(self) -> Path:
        return self.experiment_dir / "raw"

    @property
    def manifest_path(self) -> Path:
        return self.raw_dir / MANIFEST_FILENAME

    @property
    def notes_path(self) -> Path:
        return self.experiment_dir / NOTES_FILENAME

    @property
    def analysis_dir(self) -> Path:
        return self.experiment_dir / "analysis"

    @property
    def cache_dir(self) -> Path:
        return self.experiment_dir / "cache"

    @contextmanager
    def _locked(self, *, create: bool = True) -> Iterator[None]:
        # One stable lock per data root. Removing a lock inside raw/ would
        # split POSIX waiters across two inodes during empty Viewer shutdown.
        lock_path = self.experiment_dir.parent / LOCK_FILENAME
        _reject_link(lock_path)
        if create:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
        tlock = _get_process_lock(lock_path)
        deadline = time.monotonic() + self.lock_timeout_s
        if not tlock.acquire(timeout=self.lock_timeout_s):
            raise TimeoutError(f"Timed out acquiring CaptureStore lock {lock_path}")
        try:
            fh = open(lock_path, "a+b" if create else "rb")
            locked = False
            try:
                while True:
                    try:
                        if os.name == "nt":
                            import msvcrt

                            fh.seek(0)
                            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                        else:
                            import fcntl

                            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        locked = True
                        break
                    except OSError as exc:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"Timed out acquiring CaptureStore lock {lock_path} after {self.lock_timeout_s:.1f}s"
                            ) from exc
                        time.sleep(0.01)
                _reject_link(self.experiment_dir)
                _reject_link(self.raw_dir)
                _reject_link(self.manifest_path)
                if create:
                    self.raw_dir.mkdir(parents=True, exist_ok=True)
                yield
            finally:
                if locked:
                    try:
                        if os.name == "nt":
                            import msvcrt

                            fh.seek(0)
                            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                        else:
                            import fcntl

                            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    except OSError:
                        pass
                fh.close()
        finally:
            tlock.release()

    def _scan_max_seq_unlocked(self) -> int:
        max_seq = 0
        if self.manifest_path.is_file():
            for rec in self._read_records_unlocked(strict=False):
                if rec.get("record_type") == "capture":
                    seq_val = rec.get("seq")
                    if isinstance(seq_val, int) and seq_val > max_seq:
                        max_seq = seq_val
        if self.raw_dir.is_dir():
            for entry in os.scandir(self.raw_dir):
                m = _SEQ_PREFIX_RE.match(entry.name)
                if m:
                    val = int(m.group(1))
                    if val > max_seq:
                        max_seq = val
        return max_seq

    def cleanup_if_empty(self) -> bool:
        """Remove empty ``raw/`` (and ``experiment_dir`` if empty) when zero captures exist.

        Call after the Viewer's writers finish. Another store's reservations
        and reservations of other live threads keep raw/ in place.
        Returns ``True`` if an empty ``raw/`` directory was removed.
        """
        if not self.raw_dir.is_dir():
            return False
        with self._locked():
            if self._owner_pid == os.getpid():
                for marker, owner in list(self._reservations.items()):
                    if owner is threading.current_thread() or not owner.is_alive():
                        marker.unlink(missing_ok=True)
                        del self._reservations[marker]
            try:
                self.raw_dir.rmdir()
            except OSError:
                return False
            try:
                if self.experiment_dir.is_dir() and not any(self.experiment_dir.iterdir()):
                    self.experiment_dir.rmdir()
            except OSError:
                pass
            return True

    def _read_records_unlocked(self, *, strict: bool = True) -> list[dict[str, Any]]:
        if not self.manifest_path.is_file():
            return []
        raw_lines = self.manifest_path.read_bytes().split(b"\n")
        records: list[dict[str, Any]] = []
        for idx, line in enumerate(raw_lines):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                if not strict and idx == len(raw_lines) - 1:
                    break
                raise ValueError(
                    f"Corrupted JSONL line {idx + 1} in {self.manifest_path}: {exc}"
                ) from exc
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object on line {idx + 1} in {self.manifest_path}")
            records.append(parsed)
        return records

    def _append_jsonl_unlocked(self, record: Mapping[str, Any]) -> None:
        _validate_finite_numbers(record)
        line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        # Validate complete lines before changing bytes. Only a torn final
        # fragment is recoverable; a valid object without LF must survive.
        self._read_records_unlocked(strict=False)
        with open(self.manifest_path, "a+b") as fh:
            if fh.tell():
                fh.seek(-1, os.SEEK_END)
                if fh.read(1) != b"\n":
                    fh.seek(0)
                    data = fh.read()
                    start = data.rfind(b"\n") + 1
                    try:
                        json.loads(data[start:].decode("utf-8"))
                    except (ValueError, UnicodeDecodeError):
                        fh.truncate(start)
                    else:
                        fh.write(b"\n")
            fh.write(line.encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())

    def _append_note_line_unlocked(self, timestamp_utc: str, kind: str, detail: str, camera_sn: str | None) -> None:
        _reject_link(self.notes_path)
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        need_header = not self.notes_path.is_file() or self.notes_path.stat().st_size == 0
        cam_part = f" [{camera_sn}]" if camera_sn else ""
        safe_detail = " ".join(str(detail).splitlines()).strip()
        chunk = ""
        if need_header:
            chunk += f"# Experiment Notes: {self.experiment_dir.name}\n\n"
        chunk += f"- `{timestamp_utc}` **{kind}**{cam_part}: {safe_detail}\n"
        with open(self.notes_path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(chunk)
            fh.flush()
            os.fsync(fh.fileno())

    @staticmethod
    def build_filename(capture_id: str, *, part: str | None = None, ext: str = ".tiff") -> str:
        """Build a flat filename inside ``raw/`` bound to ``capture_id``."""
        cid = _sanitize_slug(capture_id, field_name="capture_id")
        ext_norm = _normalize_ext(ext)
        if part is not None and str(part).strip():
            part_slug = _sanitize_slug(part, field_name="part")
            return _validate_raw_filename(f"{cid}_{part_slug}{ext_norm}")
        return _validate_raw_filename(f"{cid}{ext_norm}")

    def allocate_capture(
        self,
        role: str,
        *,
        camera_sn: str | None = None,
        camera_tag: str | None = None,
        captured_at: datetime | None = None,
        parts: Sequence[tuple[str | None, str]] | None = None,
        ext: str = ".tiff",
    ) -> CaptureAllocation:
        """Allocate a monotonic, collision-free capture ID and filename(s) in ``raw/``.

        ``parts`` is an optional sequence of ``(part_suffix, ext)`` pairs for
        multi-file atomic captures, e.g. ``[("lf0", ".tiff"), ("lf1", ".tiff"), ("lidar0", ".npz")]``.
        If omitted, allocates a single file ``<capture_id><ext>``.
        """
        role_norm = str(role).strip().lower()
        if role_norm not in VALID_ROLES:
            raise ValueError(f"Unsupported capture role {role!r}; expected one of {sorted(VALID_ROLES)}")
        sn, tag = resolve_camera_identity(camera_sn=camera_sn, camera_tag=camera_tag)
        dt = utc_now() if captured_at is None else captured_at
        iso_utc = format_utc(dt)
        compact_utc = _format_compact_utc(dt)

        with self._locked():
            seq = self._scan_max_seq_unlocked() + 1
            while True:
                capture_id = f"{compact_utc}_{seq:04d}_{role_norm}_{tag}"
                if parts is not None:
                    if not parts:
                        raise ValueError("parts sequence must not be empty when explicitly provided")
                    planned = tuple(self.build_filename(capture_id, part=p, ext=e) for p, e in parts)
                else:
                    planned = (self.build_filename(capture_id, ext=ext),)
                if len({f.casefold() for f in planned}) != len(planned):
                    raise ValueError(f"Duplicate filenames in allocation parts: {planned}")
                if not any(os.path.lexists(self.raw_dir / fn) for fn in planned):
                    break
                seq += 1
            marker = self.raw_dir / (capture_id + ".reserve")
            marker.touch(exist_ok=False)
            if self._owner_pid != os.getpid():
                self._reservations.clear()
                self._owner_pid = os.getpid()
            self._reservations[marker] = threading.current_thread()

        return CaptureAllocation(
            capture_id=capture_id,
            seq=seq,
            captured_at_utc=iso_utc,
            role=role_norm,
            camera_sn=sn,
            camera_tag=tag,
            raw_dir=self.raw_dir,
            files=planned,
        )

    def append_capture(
        self,
        *,
        role: str,
        files: Sequence[str],
        capture_id: str | None = None,
        seq: int | None = None,
        captured_at: datetime | str | None = None,
        camera_sn: str | None = None,
        camera_tag: str | None = None,
        lens: str | None = None,
        exp_ms: float | None = None,
        gain_db: float | None = None,
        black_level: float | None = None,
        pixel_format: str | None = None,
        temp_sensor_c: float | None = None,
        temp_mainboard_c: float | None = None,
        zoom_pos: int | None = None,
        focus_pos: int | None = None,
        aperture: str | float | None = None,
        tag: str | None = None,
        note: str | None = None,
        extra: Mapping[str, Any] | None = None,
        verify_files_exist: bool = True,
    ) -> dict[str, Any]:
        """Append one capture record to ``raw/captures.jsonl``.

        Refuses duplicate ``capture_id``, path traversal, NaN/Inf values, or
        (when ``verify_files_exist=True``) missing files in ``raw/``.
        """
        role_norm = str(role).strip().lower()
        if role_norm not in VALID_ROLES:
            raise ValueError(f"Unsupported capture role {role!r}; expected one of {sorted(VALID_ROLES)}")

        if isinstance(files, (str, bytes)):
            raise ValueError("files must be a sequence of basenames")
        norm_files = [_validate_raw_filename(f) for f in files]
        if not norm_files:
            raise ValueError("Capture record must include at least one file")
        file_keys = {f.casefold() for f in norm_files}
        if len(file_keys) != len(norm_files):
            raise ValueError(f"Duplicate filenames in capture record: {norm_files}")

        sn, ctag = resolve_camera_identity(camera_sn=camera_sn, camera_tag=camera_tag)
        if captured_at is None:
            dt = utc_now()
            iso_utc = format_utc(dt)
        elif isinstance(captured_at, str):
            dt = parse_utc(captured_at)
            iso_utc = format_utc(dt)
        else:
            dt = captured_at
            iso_utc = format_utc(dt)

        with self._locked():
            existing_records = self._read_records_unlocked(strict=False)
            existing_ids = {
                rec.get("capture_id")
                for rec in existing_records
                if rec.get("record_type") == "capture"
            }
            if seq is None:
                seq_val = self._scan_max_seq_unlocked() + 1
            else:
                if type(seq) is not int or seq <= 0:
                    raise ValueError(f"seq must be a positive integer, got {seq!r}")
                seq_val = seq

            cid = (
                _sanitize_slug(capture_id, field_name="capture_id")
                if capture_id is not None
                else f"{_format_compact_utc(dt)}_{seq_val:04d}_{role_norm}_{ctag}"
            )
            if cid in existing_ids:
                raise ValueError(f"Duplicate capture_id refused: {cid!r}")
            if _SEQ_PREFIX_RE.match(cid) and cid != f"{_format_compact_utc(dt)}_{seq_val:04d}_{role_norm}_{ctag}":
                raise ValueError("Capture ID disagrees with its time, sequence, role or camera")

            for rec in existing_records:
                if rec.get("record_type") == "capture":
                    if rec["seq"] == seq_val:
                        raise ValueError(f"Duplicate seq refused: {seq_val}")
                    if any(f.casefold() in file_keys for f in rec["files"]):
                        raise ValueError("Raw file already belongs to another capture")
            marker = self.raw_dir / (cid + ".reserve")
            for pending in self.raw_dir.glob(f"????????T??????Z_{seq_val:04d}_*.reserve"):
                if pending != marker:
                    raise ValueError(f"Sequence {seq_val} reserved for another capture")
            for fn in norm_files:
                fp = self.raw_dir / fn
                _reject_link(fp)
                if _SEQ_PREFIX_RE.match(fn) and not fn.startswith((cid + ".", cid + "_")):
                    raise ValueError(f"Raw filename disagrees with capture ID: {fn}")
                if fp.exists():
                    _validate_raw_filename(fp.resolve().name)
                if verify_files_exist and not fp.is_file():
                    raise FileNotFoundError(f"Expected raw capture file does not exist: {fp}")

            hardware: dict[str, Any] = {
                "camera_sn": sn,
                "camera_tag": ctag,
                "lens": lens,
                "exp_ms": float(exp_ms) if exp_ms is not None else None,
                "gain_db": float(gain_db) if gain_db is not None else None,
                "black_level": float(black_level) if black_level is not None else None,
                "pixel_format": pixel_format,
                "temp_sensor_c": float(temp_sensor_c) if temp_sensor_c is not None else None,
                "temp_mainboard_c": float(temp_mainboard_c) if temp_mainboard_c is not None else None,
                "zoom_pos": int(zoom_pos) if zoom_pos is not None else None,
                "focus_pos": int(focus_pos) if focus_pos is not None else None,
                "aperture": aperture,
            }
            record: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "record_type": "capture",
                "capture_id": cid,
                "seq": seq_val,
                "captured_at_utc": iso_utc,
                "role": role_norm,
                "files": norm_files,
                "hardware": hardware,
                "tag": tag,
                "note": note,
            }
            if extra:
                record["extra"] = dict(extra)

            self._append_jsonl_unlocked(record)
            marker.unlink(missing_ok=True)
            self._reservations.pop(marker, None)
            return record

    def invalidate(
        self,
        target_capture_id: str,
        reason: str,
        *,
        at: datetime | str | None = None,
    ) -> dict[str, Any]:
        """Append a soft-undo / bad-frame invalidation entry for ``target_capture_id``."""
        reason_clean = str(reason).strip()
        if not reason_clean:
            raise ValueError("Invalidation reason must not be empty")
        iso_utc = format_utc(parse_utc(at) if isinstance(at, str) else at)

        with self._locked():
            existing = self._read_records_unlocked(strict=False)
            known_ids = {
                rec.get("capture_id")
                for rec in existing
                if rec.get("record_type") == "capture"
            }
            if target_capture_id not in known_ids:
                raise KeyError(f"Cannot invalidate unknown capture_id: {target_capture_id!r}")

            record: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "record_type": "invalidate",
                "target_capture_id": target_capture_id,
                "reason": reason_clean,
                "recorded_at_utc": iso_utc,
            }
            self._append_jsonl_unlocked(record)
            return record

    def append_event(
        self,
        event_kind: str,
        detail: str,
        *,
        at: datetime | str | None = None,
        camera_sn: str | None = None,
        hardware_affected: str | Sequence[str] | None = None,
        invalidates_roles: Sequence[str] | None = None,
        mirror_notes: bool = True,
    ) -> dict[str, Any]:
        """Append a timeline event (power-on, hardware change, relocation, or note).

        Events with ``event_kind == "hardware_change"`` act as reference-matching
        barriers in :meth:`find_matching_ref` for affected cameras and roles
        (defaulting to ``["white", "dark"]`` unless ``invalidates_roles`` narrows
        it, e.g. ``["white"]`` for a lens/focus adjustment).
        """
        kind = str(event_kind).strip().lower()
        if kind not in VALID_EVENT_KINDS:
            raise ValueError(f"Unsupported event_kind {event_kind!r}; expected one of {sorted(VALID_EVENT_KINDS)}")
        detail_clean = str(detail).strip()
        if not detail_clean:
            raise ValueError("Event detail must not be empty")
        iso_utc = format_utc(parse_utc(at) if isinstance(at, str) else at)

        affected: str | list[str] | None
        camera_sn = camera_sn.strip() if camera_sn else None
        if hardware_affected is None:
            if kind == "hardware_change":
                affected = [camera_sn] if camera_sn else "all"
            else:
                affected = None
        elif isinstance(hardware_affected, str):
            affected = hardware_affected.strip()
        else:
            affected = [x.strip() for x in hardware_affected]
        if kind == "hardware_change" and (not affected or isinstance(affected, list) and not all(affected)):
            raise ValueError("hardware_change needs a nonempty affected camera scope")

        inv_roles: list[str] | None
        if invalidates_roles is not None:
            if isinstance(invalidates_roles, str) or not invalidates_roles:
                raise ValueError("invalidates_roles must be a nonempty sequence of roles")
            inv_roles = [str(r).strip().lower() for r in invalidates_roles]
            bad = [r for r in inv_roles if r not in ("white", "dark")]
            if bad:
                raise ValueError(f"invalidates_roles only supports 'white'/'dark', got {bad!r}")
        elif kind == "hardware_change":
            inv_roles = ["white", "dark"]
        else:
            inv_roles = None

        record: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "record_type": "event",
            "event_kind": kind,
            "recorded_at_utc": iso_utc,
            "camera_sn": camera_sn,
            "hardware_affected": affected,
            "invalidates_roles": inv_roles,
            "detail": detail_clean,
        }
        with self._locked():
            if mirror_notes:
                _reject_link(self.notes_path)
            self._append_jsonl_unlocked(record)
            if mirror_notes:
                self._append_note_line_unlocked(iso_utc, kind, detail_clean, camera_sn)
        return record

    def read_records(self, *, strict: bool = True) -> list[dict[str, Any]]:
        """Read all raw JSONL records without creating any directories."""
        for path in (self.experiment_dir, self.raw_dir, self.manifest_path):
            _reject_link(path)
        if not self.manifest_path.is_file():
            return []
        lock_path = self.experiment_dir.parent / LOCK_FILENAME
        if not lock_path.exists():
            # Read-only archive without a writer lock. If a writer attached
            # during the snapshot, reread under its permanent lock.
            try:
                records = self._read_records_unlocked(strict=strict)
            except ValueError:
                if not lock_path.exists():
                    raise
            else:
                if not lock_path.exists():
                    return records
        with self._locked(create=False):
            return self._read_records_unlocked(strict=strict)

    def iter_captures(
        self,
        *,
        role: str | None = None,
        camera_sn: str | None = None,
        tag: str | None = None,
        include_invalid: bool = False,
        strict: bool = True,
    ) -> list[dict[str, Any]]:
        """Return capture records with computed ``valid`` / ``invalid_reason`` status."""
        records = self.read_records(strict=strict)
        invalid_reasons: dict[str, str] = {}
        for rec in records:
            if rec.get("record_type") == "invalidate":
                tid = rec.get("target_capture_id")
                if isinstance(tid, str):
                    invalid_reasons[tid] = str(rec.get("reason", ""))

        out: list[dict[str, Any]] = []
        for rec in records:
            if rec.get("record_type") != "capture":
                continue
            cid = str(rec["capture_id"])
            is_valid = cid not in invalid_reasons
            if not include_invalid and not is_valid:
                continue
            if role is not None and rec.get("role") != role:
                continue
            hw = rec.get("hardware") or {}
            if camera_sn is not None and hw.get("camera_sn") != camera_sn:
                continue
            if tag is not None and rec.get("tag") != tag:
                continue
            item = dict(rec)
            item["valid"] = is_valid
            if not is_valid:
                item["invalid_reason"] = invalid_reasons[cid]
            out.append(item)
        return out

    def find_matching_ref(
        self,
        target: Mapping[str, Any] | str,
        ref_role: str,
        *,
        match_exp: bool | None = None,
        match_gain: bool = True,
        match_black_level: bool = True,
        match_pixel_format: bool = True,
        match_zoom: bool | None = None,
        match_focus: bool | None = None,
        match_lens: bool | None = None,
        match_aperture: bool | None = None,
        ref_tag: str | None = None,
        max_dt_s: float | None = None,
        allow_across_hardware_change: bool = False,
        allow_uncertain_time: bool = False,
        strict: bool = True,
    ) -> RefMatch | None:
        """Find the nearest valid ``white`` or ``dark`` reference matching ``target``.

        Physics-faithful defaults:
        - ``dark``: matches ``camera_sn``, ``exp_ms``, ``gain_db``, ``black_level``,
          ``pixel_format`` (independent of lens zoom/focus/aperture).
        - ``white``: matches ``camera_sn``, ``gain_db``, ``black_level``,
          ``pixel_format``, ``lens``, ``zoom_pos``, ``focus_pos``, ``aperture``
          (exposure differs by design between scene and flat-field white).

        Any intervening ``event_kind == "hardware_change"`` affecting the target
        camera blocks matching unless ``allow_across_hardware_change=True``.
        Chronological matching with a provisional legacy timestamp requires
        ``allow_uncertain_time=True`` on the analysis call.
        """
        ref_role_norm = str(ref_role).strip().lower()
        if ref_role_norm not in ("white", "dark"):
            raise ValueError(f"ref_role must be 'white' or 'dark', got {ref_role!r}")

        records = self.read_records(strict=strict)
        invalid_ids = {
            rec["target_capture_id"]
            for rec in records
            if rec.get("record_type") == "invalidate" and isinstance(rec.get("target_capture_id"), str)
        }

        if isinstance(target, str):
            target_rec = next(
                (r for r in records if r.get("record_type") == "capture" and r.get("capture_id") == target),
                None,
            )
            if target_rec is None:
                raise KeyError(f"Target capture_id not found: {target!r}")
        else:
            target_rec = dict(target)

        if not allow_uncertain_time and (target_rec.get("extra") or {}).get("time_uncertain"):
            return None
        t_hw = target_rec.get("hardware") or {}
        t_sn = t_hw.get("camera_sn")
        t_dt = parse_utc(str(target_rec["captured_at_utc"]))
        t_cid = target_rec.get("capture_id")

        if ref_role_norm == "dark":
            chk_exp = True if match_exp is None else match_exp
            chk_zoom = False if match_zoom is None else match_zoom
            chk_focus = False if match_focus is None else match_focus
            chk_lens = False if match_lens is None else match_lens
            chk_aperture = False if match_aperture is None else match_aperture
        else:
            chk_exp = False if match_exp is None else match_exp
            chk_zoom = True if match_zoom is None else match_zoom
            chk_focus = True if match_focus is None else match_focus
            chk_lens = True if match_lens is None else match_lens
            chk_aperture = True if match_aperture is None else match_aperture

        field_checks: list[tuple[str, bool]] = [
            ("camera_sn", True),
            ("exp_ms", chk_exp),
            ("gain_db", match_gain),
            ("black_level", match_black_level),
            ("pixel_format", match_pixel_format),
            ("lens", chk_lens),
            ("zoom_pos", chk_zoom),
            ("focus_pos", chk_focus),
            ("aperture", chk_aperture),
        ]
        active_fields = tuple(name for name, enabled in field_checks if enabled)

        # Collect hardware_change timestamps + record positions affecting target camera.
        hw_change_events: list[tuple[int, datetime]] = []
        target_idx: int | None = None
        for idx, rec in enumerate(records):
            if rec.get("record_type") == "capture" and rec.get("capture_id") == t_cid:
                target_idx = idx
            elif rec.get("record_type") == "event" and rec.get("event_kind") == "hardware_change":
                ev_roles = rec.get("invalidates_roles")
                if ev_roles is not None and ref_role_norm not in ev_roles:
                    continue
                affected = rec.get("hardware_affected") or rec.get("camera_sn")
                affects_target = (
                    affected is None
                    or affected == "all"
                    or (isinstance(affected, list) and (t_sn is None or t_sn in affected or "all" in affected))
                    or (isinstance(affected, str) and t_sn is not None and affected == t_sn)
                )
                if affects_target:
                    hw_change_events.append((idx, parse_utc(str(rec["recorded_at_utc"]))))

        best: tuple[tuple[float, int, int], RefMatch] | None = None
        for idx, rec in enumerate(records):
            if rec.get("record_type") != "capture":
                continue
            if rec.get("role") != ref_role_norm:
                continue
            if not allow_uncertain_time and (rec.get("extra") or {}).get("time_uncertain"):
                continue
            if ref_tag is not None and rec.get("tag") != ref_tag:
                continue
            rcid = str(rec["capture_id"])
            if rcid in invalid_ids or rcid == t_cid:
                continue

            r_hw = rec.get("hardware") or {}
            if not all(_values_match(t_hw.get(f), r_hw.get(f)) for f in active_fields):
                continue

            r_dt = parse_utc(str(rec["captured_at_utc"]))
            dt_s = (t_dt - r_dt).total_seconds()
            abs_dt = abs(dt_s)
            if max_dt_s is not None and abs_dt > max_dt_s:
                continue

            # Determine if a hardware_change event occurred between ref and target.
            # Physical time dominates append order. At equal times compare
            # *only* the tied endpoint's row. An external target with no row
            # can be on either side of an event at its exact timestamp.
            r_key = (r_dt, idx)
            t_key = (t_dt, target_idx if target_idx is not None else -1)
            lo, hi = sorted((r_key, t_key))
            crossed = any(
                lo < (ev_dt, ev_idx) < hi or (target_idx is None and ev_dt == t_dt)
                for ev_idx, ev_dt in hw_change_events
            )
            if crossed and not allow_across_hardware_change:
                continue

            t_ts = t_hw.get("temp_sensor_c")
            r_ts = r_hw.get("temp_sensor_c")
            d_ts = (float(t_ts) - float(r_ts)) if (t_ts is not None and r_ts is not None) else None

            t_mb = t_hw.get("temp_mainboard_c")
            r_mb = r_hw.get("temp_mainboard_c")
            d_mb = (float(t_mb) - float(r_mb)) if (t_mb is not None and r_mb is not None) else None

            # Sort key: smallest |dt_s|, prefer ref captured before target (dt_s >= 0), then latest seq.
            sort_key = (abs_dt, int(r_key > t_key), -int(rec.get("seq", 0)))
            cand = RefMatch(
                ref=dict(rec, valid=True),
                dt_s=dt_s,
                d_temp_sensor_c=d_ts,
                d_temp_mainboard_c=d_mb,
                crossed_hardware_change=crossed,
                matched_fields=active_fields,
            )
            if best is None or sort_key < best[0]:
                best = (sort_key, cand)

        return None if best is None else best[1]

    def build_legacy_path_index(
        self,
        *,
        legacy_source: str | None = None,
        camera_sn: str | None = None,
        include_invalid: bool = False,
        include_analysis: bool = True,
        strict: bool = True,
    ) -> dict[str, Path]:
        """Map original legacy relative paths to migrated on-disk paths.

        Reads ``extra.legacy_files`` recorded in ``raw/captures.jsonl``. When
        ``legacy_source`` is provided or all matching entries share one legacy
        source without colliding relative paths, keys are ``legacy_rel_path``
        (e.g. ``"ST01/lf_raw.tif"``). When multiple merged legacy sources share
        a relative path and ``legacy_source`` is omitted, keys are prefixed with
        ``"<legacy_source>/<legacy_rel_path>"`` so entries never silently
        overwrite one another.
        """
        entries: list[tuple[str, str, Path]] = []
        seen_station_analysis: set[tuple[str, str, str]] = set()
        for rec in self.iter_captures(camera_sn=camera_sn, include_invalid=include_invalid, strict=strict):
            extra = rec.get("extra") if isinstance(rec.get("extra"), dict) else {}
            lfiles = extra.get("legacy_files")
            if not isinstance(lfiles, dict):
                continue
            rec_bucket = extra.get("legacy_bucket") if isinstance(extra.get("legacy_bucket"), str) else None
            for raw_name, info in lfiles.items():
                if not isinstance(info, dict):
                    continue
                src = str(info.get("legacy_source") or extra.get("legacy_source") or "")
                rel_raw = info.get("legacy_rel_path")
                if not isinstance(rel_raw, str) or not rel_raw.strip():
                    continue
                if not _legacy_source_matches(src, rec_bucket, legacy_source):
                    continue
                rel = _normalize_legacy_rel(rel_raw)
                entries.append((src, rel, self._legacy_payload(rec, raw_name)))
                if include_analysis and rec_bucket:
                    parent_rel = Path(rel).parent.as_posix()
                    seen_station_analysis.add((src, rec_bucket, parent_rel))

        if include_analysis:
            for src, bucket, station_rel in sorted(seen_station_analysis):
                for fp in self._legacy_companions(bucket, station_rel):
                    entries.append((src, (Path(station_rel) / fp.name).as_posix(), fp))

        rels = [rel for _, rel, _ in entries]
        use_prefix = len(set(rels)) != len(rels)
        index: dict[str, Path] = {}
        for src, rel, path in entries:
            key = f"{src}/{rel}" if (use_prefix and src) else rel
            if key in index and index[key] != path:
                raise ValueError(f"Ambiguous legacy path: {key}")
            index[key] = path
        return index

    def _legacy_payload(self, record: Mapping[str, Any], name: str) -> Path:
        path = self.raw_dir / _validate_raw_filename(name)
        if name not in record["files"]:
            raise ValueError(f"Legacy payload outside capture: {name}")
        _reject_link(path)
        return path

    def _legacy_companions(self, bucket: str, station: str) -> Iterator[Path]:
        base = self.analysis_dir / _normalize_legacy_rel(bucket)
        directory = base if station == "." else base / _normalize_legacy_rel(station)
        for path in (directory, *directory.parents):
            _reject_link(path)
            if path == self.experiment_dir:
                break
        if directory.is_dir():
            for path in sorted(directory.iterdir()):
                _reject_link(path)
                if path.is_file():
                    yield path

    def iter_legacy_stations(
        self,
        *,
        legacy_source: str | None = None,
        camera_sn: str | None = None,
        role: str | None = None,
        include_invalid: bool = False,
        strict: bool = True,
    ) -> list[LegacyStationView]:
        """Reconstruct legacy station-directory views from migrated captures."""
        grouped: dict[tuple[str, str], dict[str, Any]] = {}
        order: list[tuple[str, str]] = []

        for rec in self.iter_captures(role=role, camera_sn=camera_sn, include_invalid=include_invalid, strict=strict):
            extra = rec.get("extra") if isinstance(rec.get("extra"), dict) else {}
            lfiles = extra.get("legacy_files")
            if not isinstance(lfiles, dict) or not lfiles:
                continue
            rec_bucket = extra.get("legacy_bucket") if isinstance(extra.get("legacy_bucket"), str) else None
            for raw_name, info in lfiles.items():
                if not isinstance(info, dict):
                    continue
                src = str(info.get("legacy_source") or extra.get("legacy_source") or "")
                rel_raw = info.get("legacy_rel_path")
                if not isinstance(rel_raw, str) or not rel_raw.strip():
                    continue
                if not _legacy_source_matches(src, rec_bucket, legacy_source):
                    continue
                rel = _normalize_legacy_rel(rel_raw)
                p_rel = Path(rel)
                st_name = p_rel.parent.as_posix() if p_rel.parent != Path(".") else "."
                gkey = (src, st_name)
                if gkey not in grouped:
                    grouped[gkey] = {
                        "name": st_name,
                        "legacy_source": src or None,
                        "legacy_bucket": rec_bucket,
                        "capture_id": str(rec.get("capture_id") or ""),
                        "files": {},
                        "record": rec,
                    }
                    order.append(gkey)
                files = grouped[gkey]["files"]
                path = self._legacy_payload(rec, raw_name)
                if p_rel.name in files and files[p_rel.name] != path:
                    raise ValueError(f"Ambiguous legacy file in {src}: {rel}")
                files[p_rel.name] = path

        views: list[LegacyStationView] = []
        for gkey in order:
            item = grouped[gkey]
            bucket = item["legacy_bucket"]
            st_name = item["name"]
            if bucket:
                for fp in self._legacy_companions(bucket, st_name):
                    if fp.name in item["files"]:
                        raise ValueError(f"Ambiguous raw and analysis file: {st_name}/{fp.name}")
                    item["files"][fp.name] = fp
            views.append(
                LegacyStationView(
                    name=st_name,
                    legacy_source=item["legacy_source"],
                    legacy_bucket=bucket,
                    capture_id=item["capture_id"] or None,
                    files=item["files"],
                    record=item["record"],
                    station_dir=None,
                )
            )
        return views


@dataclasses.dataclass(frozen=True)
class LegacyStationView:
    """Unified view of one legacy station directory or migrated capture unit.

    Allows existing analysis and calibration readers to consume either an
    unmigrated station subfolder (``station_dir / "lf_raw.tif"``) or a migrated
    topic directory (``<topic>/raw/<cid>_lf_raw.tif`` plus companion derived
    files under ``<topic>/analysis/<legacy_bucket>/<station_rel>/``) through
    the same lookup interface.
    """

    name: str
    legacy_source: str | None
    legacy_bucket: str | None
    capture_id: str | None
    files: dict[str, Path]
    record: dict[str, Any] | None = None
    station_dir: Path | None = None

    def file(self, name: str) -> Path | None:
        return self.files.get(name)

    def has(self, name: str) -> bool:
        path = self.files.get(name)
        return path is not None and path.is_file()

    def load_meta(self) -> dict[str, Any]:
        for key in ("meta.json", "station_meta.json", "dark_meta.json"):
            path = self.files.get(key)
            if path is not None and path.is_file():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        return data
                except (OSError, json.JSONDecodeError, UnicodeError):
                    pass
        return {}

    def glob(self, pattern: str) -> list[Path]:
        return [
            self.files[key]
            for key in sorted(self.files)
            if fnmatch.fnmatch(key, pattern) and self.files[key].is_file()
        ]


def _normalize_legacy_rel(rel: str) -> str:
    cleaned = str(rel).replace("\\", "/").strip()
    if not cleaned:
        raise ValueError("Empty legacy relative path")
    parts = [p for p in cleaned.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." or ":" in p for p in parts) or cleaned.startswith("/"):
        raise ValueError(f"Unsafe legacy relative path: {rel!r}")
    return "/".join(parts)


def _legacy_source_matches(
    actual_source: str | None,
    actual_bucket: str | None,
    query: str | None,
) -> bool:
    if query is None:
        return True
    q = str(query).replace("\\", "/").strip().strip("/")
    if not q:
        return True
    src_norm = (actual_source or "").replace("\\", "/").strip().strip("/")
    bkt_norm = (actual_bucket or "").replace("\\", "/").strip().strip("/")
    return src_norm == q or src_norm.endswith("/" + q) or (bkt_norm != "" and bkt_norm == q)


def resolve_topic_asset(*candidates: Path | str) -> Path:
    """Return the first existing candidate path, or the first candidate as fallback."""
    if not candidates:
        raise ValueError("resolve_topic_asset requires at least one candidate path")
    paths = [Path(c) for c in candidates]
    for path in paths:
        if path.exists():
            return path
    return paths[0]


def iter_station_views(
    root_dir: Path | str,
    *,
    legacy_source: str | None = None,
    camera_sn: str | None = None,
    role: str | None = None,
    include_invalid: bool = False,
    recursive_legacy: bool = False,
) -> list[LegacyStationView]:
    """Enumerate station units from either a migrated topic dir or a legacy folder."""
    base = Path(root_dir)
    if (base / "raw" / MANIFEST_FILENAME).is_file():
        return CaptureStore(base).iter_legacy_stations(
            legacy_source=legacy_source,
            camera_sn=camera_sn,
            role=role,
            include_invalid=include_invalid,
        )
    if not base.is_dir():
        return []
    views: list[LegacyStationView] = []
    if recursive_legacy:
        dirs = sorted(p for p in base.rglob("*") if p.is_dir())
    else:
        dirs = sorted(p for p in base.iterdir() if p.is_dir())
    for d in dirs:
        files = {f.name: f for f in sorted(d.iterdir()) if f.is_file()}
        if not files:
            continue
        rel = d.relative_to(base).as_posix()
        views.append(
            LegacyStationView(
                name=rel,
                legacy_source=None,
                legacy_bucket=None,
                capture_id=None,
                files=files,
                record=None,
                station_dir=d,
            )
        )
    return views


def resolve_station_view(
    station_or_topic: Path | str,
    station_name: str | None = None,
    *,
    legacy_source: str | None = None,
    camera_sn: str | None = None,
    include_invalid: bool = False,
) -> LegacyStationView | None:
    """Resolve one station from either a legacy directory or a migrated topic root."""
    base = Path(station_or_topic)
    if (base / "raw" / MANIFEST_FILENAME).is_file():
        if not station_name:
            return None
        target = "." if station_name == "." else _normalize_legacy_rel(station_name)
        stations = CaptureStore(base).iter_legacy_stations(
            legacy_source=legacy_source,
            camera_sn=camera_sn,
            include_invalid=include_invalid,
        )
        matches = [st for st in stations if st.name == target]
        if not matches and "/" not in target:
            matches = [st for st in stations if Path(st.name).name == target]
        return matches[0] if len(matches) == 1 else None

    target_dir = base if not station_name or station_name == "." else base / _normalize_legacy_rel(station_name)
    if not target_dir.is_dir():
        return None
    files = {f.name: f for f in sorted(target_dir.iterdir()) if f.is_file()}
    return LegacyStationView(
        name=station_name or target_dir.name,
        legacy_source=None,
        legacy_bucket=None,
        capture_id=None,
        files=files,
        record=None,
        station_dir=target_dir,
    )


def add_capture_store_args(parser: argparse.ArgumentParser) -> None:
    """Attach optional topic-store CLI flags without altering existing flags."""
    grp = parser.add_argument_group("capture store (optional topic-level flat raw layout)")
    grp.add_argument(
        "--experiment-dir",
        default=None,
        help="Optional topic experiment root (<YYYYMMDD>_<topic>) using flat raw/ + captures.jsonl.",
    )
    grp.add_argument(
        "--capture-role",
        default="data",
        choices=sorted(VALID_ROLES),
        help="Capture role recorded in captures.jsonl (default: data).",
    )
    grp.add_argument(
        "--capture-tag",
        default=None,
        help="Optional free-form label stored per capture record (e.g. board2, covered, M3).",
    )
    grp.add_argument(
        "--capture-note",
        default=None,
        help="Optional note attached to capture records or logged to notes.md.",
    )


__all__ = [
    "CAMERA_SN_TO_TAG",
    "CAMERA_TAG_TO_SN",
    "CaptureAllocation",
    "CaptureStore",
    "LOCK_FILENAME",
    "LegacyStationView",
    "MANIFEST_FILENAME",
    "NOTES_FILENAME",
    "RefMatch",
    "SCHEMA_VERSION",
    "VALID_EVENT_KINDS",
    "VALID_ROLES",
    "add_capture_store_args",
    "format_utc",
    "iter_station_views",
    "parse_utc",
    "resolve_camera_identity",
    "resolve_station_view",
    "resolve_topic_asset",
    "utc_now",
]
