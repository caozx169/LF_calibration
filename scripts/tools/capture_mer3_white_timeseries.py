"""Continuously acquire MER3 Bayer frames, saving timed white-field bursts.

Uses the installed Galaxy Python wrapper, as capture_galaxy_exposure_stack does.
No image correction, automatic exposure, timestamp reset, or thermal inference.
The camera stays streaming between bursts; unsaved frames are received/discarded.
All intervals are relative to stream start, NOT assumed camera power-on time.

Examples (run with a conda Python):
  python capture_mer3_white_timeseries.py plan
  python capture_mer3_white_timeseries.py capture --output D:/mer3_thermal/run_001
  python capture_mer3_white_timeseries.py status --output D:/mer3_thermal/run_001
Create STOP inside the run directory to stop gracefully. Existing runs are never
resumed or overwritten: a restart is a separate acquisition with a separate clock.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import sys
import time
import types

import numpy as np


SHAPE = (4504, 4504)
FIXED_FEATURES = (
    "DeviceModelName", "DeviceSerialNumber", "Width", "Height", "OffsetX", "OffsetY",
    "PixelFormat", "BinningHorizontal", "BinningVertical", "DecimationHorizontal",
    "DecimationVertical", "ReverseX", "ReverseY", "ExposureTime", "ExposureAuto",
    "Gain", "GainAuto", "BlackLevel", "BlackLevelAuto", "BlackLevelSelector",
    "BalanceWhiteAuto", "GammaEnable", "AcquisitionMode", "TriggerMode",
    "AcquisitionFrameRateMode", "AcquisitionFrameRate",
)
REQUIRED = {
    "DeviceModelName", "DeviceSerialNumber", "Width", "Height", "OffsetX", "OffsetY",
    "PixelFormat", "ExposureTime", "ExposureAuto", "Gain", "GainAuto", "BlackLevel",
    "AcquisitionMode", "TriggerMode",
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def scalar(value):
    return value[0] if isinstance(value, (tuple, list)) else value


def write_json(path, value):
    """Atomic status update; only mutable run metadata is replaced."""
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def schedule(duration_s, early_until_s=1800, middle_until_s=7200,
             early_interval_s=60, middle_interval_s=300, late_interval_s=600):
    values = (duration_s, early_interval_s, middle_interval_s, late_interval_s)
    if not all(math.isfinite(x) and x > 0 for x in values):
        raise ValueError("Duration and intervals must be finite and positive")
    if not (math.isfinite(early_until_s) and math.isfinite(middle_until_s)
            and 0 <= early_until_s <= middle_until_s):
        raise ValueError("Invalid phase boundaries")
    times = [0.0]
    while times[-1] < duration_s:
        t = times[-1]
        if t < early_until_s:
            nxt = min(t + early_interval_s, early_until_s)
        elif t < middle_until_s:
            nxt = min(t + middle_interval_s, middle_until_s)
        else:
            nxt = t + late_interval_s
        times.append(min(nxt, duration_s))
    return times


def settings(camera):
    result = {}
    for name in FIXED_FEATURES:
        feature = getattr(camera, name, None)
        if feature is None or not feature.is_implemented() or not feature.is_readable():
            if name in REQUIRED:
                raise RuntimeError(f"Required camera feature unavailable: {name}")
            continue
        result[name] = feature.get()
    return result


def telemetry(camera):
    result = {}
    for name in ("DeviceTemperatureSelector", "DeviceTemperature", "TimestampTickFrequency",
                 "CurrentAcquisitionFrameRate"):
        try:
            feature = getattr(camera, name)
            if feature.is_implemented() and feature.is_readable():
                result[name] = feature.get()
        except Exception as exc:
            result[name + "_read_error"] = str(exc)
    return result


def validate_camera(original, serial):
    expected = {"DeviceModelName": "MER3-2020-42U3DC", "DeviceSerialNumber": serial,
                "Width": SHAPE[1], "Height": SHAPE[0], "OffsetX": 0, "OffsetY": 0}
    for name, value in expected.items():
        if original[name] != value:
            raise RuntimeError(f"Wrong camera/ROI: {name}={original[name]!r}, expected {value!r}")
    if original["PixelFormat"][1] != "BayerRG8":
        raise RuntimeError("Expected native BayerRG8; pixel format will not be changed")
    for name in ("BinningHorizontal", "BinningVertical", "DecimationHorizontal", "DecimationVertical"):
        if name in original and original[name] != 1:
            raise RuntimeError(f"{name} must be 1")
    for name in ("ReverseX", "ReverseY"):
        if original.get(name, False):
            raise RuntimeError(f"{name} must be disabled")


def configure(camera, args, original, changed):
    # Record before each mutation so even a failed setter is restored on exit.
    requests = [("ExposureAuto", 0), ("GainAuto", 0), ("BalanceWhiteAuto", 0),
                ("BlackLevelAuto", 0), ("GammaEnable", False),
                ("AcquisitionMode", 2), ("TriggerMode", 0),
                ("ExposureTime", args.exposure_ms * 1000), ("Gain", args.gain_db)]
    if args.black_level is not None:
        requests.append(("BlackLevel", args.black_level))
    for name, value in requests:
        if name not in original:
            continue
        if scalar(original[name]) != value:
            changed.append(name)
            getattr(camera, name).set(value)
    effective = settings(camera)
    for name, expected in requests:
        if name in effective and not math.isclose(float(scalar(effective[name])), float(expected), abs_tol=0.01):
            raise RuntimeError(f"Camera did not apply {name}: {effective[name]!r} vs {expected}")
    return effective


def raw_stats(raw):
    hist = np.bincount(raw.ravel(), minlength=256)
    cdf = hist.cumsum()
    percentiles = [int(np.searchsorted(cdf, p * raw.size)) for p in (.01, .5, .99, .999)]
    return {"mean_dn": float(np.dot(np.arange(256), hist) / raw.size),
            "p01_p50_p99_p999_dn": percentiles, "min_dn": int(raw.min()), "max_dn": int(raw.max()),
            "at_zero_fraction": float(hist[0] / raw.size),
            "at_254_255_fraction": float((hist[254] + hist[255]) / raw.size)}


def save_burst(output, index, frames, due_s, effective, camera_telemetry, complete=True):
    folder = output / f"sample_{index:04d}"
    folder.mkdir(exist_ok=False)
    records = []
    for repeat, (raw, row) in enumerate(frames):
        path = folder / f"frame_{repeat:02d}.raw"
        temp = path.with_suffix(".raw.part")
        with temp.open("xb") as handle:
            raw.tofile(handle)
            handle.flush()
            os.fsync(handle.fileno())
        if temp.stat().st_size != raw.size:
            raise RuntimeError(f"Incomplete RAW write: {temp}")
        # A new, exclusively-created sample directory prevents name collisions.
        temp.rename(path)
        digest = hashlib.sha256(memoryview(raw)).hexdigest()
        records.append(dict(row, raw=str(path.relative_to(output)), bytes=raw.size, sha256=digest,
                            **raw_stats(raw)))
    result = {"sample_index": index, "complete": complete, "scheduled_elapsed_s": due_s,
              "first_frame_delay_s": frames[0][1]["elapsed_since_stream_start_s"] - due_s,
              "settings": effective, "telemetry": camera_telemetry, "frames": records}
    write_json(folder / "sample.json", result)
    return result


def capture(args, manager, clock=time.monotonic):
    """One bounded stream. Dependency injection permits tests without hardware."""
    output = args.output.resolve()
    times = schedule(args.duration_minutes * 60)
    # Fail before opening the camera if storage cannot accommodate the planned RAWs.
    output.parent.mkdir(parents=True, exist_ok=True)
    expected_bytes = len(times) * args.frames * math.prod(SHAPE)
    if shutil.disk_usage(output.parent).free < expected_bytes + 512 * 1024**2:
        raise RuntimeError(f"Insufficient disk space: RAW plan requires {expected_bytes} bytes")
    output.mkdir(exist_ok=False)
    state = {"status": "initializing", "host": socket.gethostname(), "pid": os.getpid(),
             "created_at_utc": utc(), "output": str(output), "serial": args.serial,
             "camera_released": False, "settings_restored": False, "frames_received": 0,
             "incomplete_frames": 0, "receive_timeouts": 0, "saved_samples": 0, "saved_raw_frames": 0,
             "schedule_elapsed_s": times, "frames_per_sample": args.frames,
             "planned_raw_bytes": expected_bytes, "power_on_utc_user_record": args.power_on_utc,
             "manual_aperture": args.aperture_label, "manual_focus": args.focus_note,
             "assembly_note": args.assembly_note, "continuous_acquisition": True,
             "clock_note": "Schedule uses host monotonic time since stream_on. Device timestamp is raw ticks; no reset and no assumed uptime origin.",
             "raw_format": {"shape": list(SHAPE), "dtype": "uint8", "pixel_format": "BayerRG8",
                            "processing": "none; native sensor orientation"}}
    camera = None
    streaming = False
    changed, original = [], {}
    failure = None
    cleanup_errors = []
    pending = []
    index = 0
    manifest = output / "capture_manifest.json"
    write_json(manifest, state)
    try:
        _, devices = manager.update_all_device_list(2000)
        state["enumerated_devices"] = devices
        matches = [d for d in devices if d["sn"] == args.serial]
        if len(matches) != 1:
            raise RuntimeError(f"Expected serial {args.serial} exactly once; found {len(matches)}")
        # SDK default exclusive/control access; fail if occupied, never disconnect a viewer.
        camera = manager.open_device_by_sn(args.serial)
        original = settings(camera)
        state["original_settings"] = original
        validate_camera(original, args.serial)
        effective = configure(camera, args, original, changed)
        state["effective_settings"] = effective
        state["initial_telemetry"] = telemetry(camera)
        (output / "capture_note.txt").write_text(
            "MER3 fixed-aperture white-foam time series\n"
            + f"Host: {state['host']}\nManual aperture: {args.aperture_label}\n"
            + f"Focus: {args.focus_note}\nAssembly: {args.assembly_note}\n"
            + f"Power-on UTC (user record, not inferred): {args.power_on_utc}\n"
            + "Dark reference: not collected automatically; no lens-cap manipulation.\n"
            + "BlackLevel feature units are SDK units, not a verified dark mean in DN.\n"
            + json.dumps(effective, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        # The native command can succeed before Python returns (or is interrupted).
        streaming = True
        camera.stream_on()
        started = clock()
        state.update(status="capturing", stream_started_at_utc=utc())
        write_json(manifest, state)
        print(json.dumps({"event": "started", "output": str(output), "samples": len(times)}), flush=True)
        stream = camera.data_stream[0]
        last_good = last_status = started
        last_id = last_ticks = None
        while index < len(times):
            now = clock()
            if (output / "STOP").exists():
                state["status"] = "stopped"
                break
            # Settings are checked before every saved burst, even in the final sample.
            if not pending and now - started >= times[index]:
                observed = settings(camera)
                if observed != effective:
                    raise RuntimeError(f"Camera settings changed during fixed-parameter capture: {observed}")
            image = stream.get_image(timeout=1000)
            now = clock()
            if image is None or image.get_status() != 0:
                state["receive_timeouts" if image is None else "incomplete_frames"] += 1
                if now - last_good > 15:
                    raise RuntimeError("No complete frame received for 15 seconds")
            else:
                last_good = now
                frame_id, ticks = int(image.get_frame_id()), int(image.get_timestamp())
                if last_ticks is not None and ticks <= last_ticks:
                    raise RuntimeError("Device timestamp stopped or moved backwards; do not splice a restarted camera")
                if last_id is not None and frame_id <= last_id:
                    raise RuntimeError("Frame ID repeated or moved backwards; camera/stream may have restarted")
                last_id, last_ticks = frame_id, ticks
                state.update(frames_received=state["frames_received"] + 1,
                             last_frame_id=frame_id, last_device_timestamp_ticks=ticks,
                             last_frame_received_at_utc=utc())
                if now - started >= times[index]:
                    raw = image.get_numpy_array()
                    if raw is None or raw.shape != SHAPE or raw.dtype != np.uint8:
                        raise RuntimeError("Unexpected native RAW shape/dtype")
                    pending.append((raw.copy(), {"frame_id": frame_id, "device_timestamp_ticks": ticks,
                                   "received_at_utc": state["last_frame_received_at_utc"],
                                   "elapsed_since_stream_start_s": now - started}))
                    if len(pending) == args.frames:
                        if settings(camera) != effective:
                            raise RuntimeError("Camera settings changed within a saved burst")
                        result = save_burst(output, index, pending, times[index], effective, telemetry(camera))
                        # Tiny index entries plus complete per-sample metadata; no growing RAW arrays in memory.
                        with (output / "samples.jsonl").open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(result, allow_nan=False) + "\n")
                        state.update(saved_samples=index + 1, saved_raw_frames=(index + 1) * args.frames,
                                     latest_sample=result)
                        print(json.dumps({"event": "sample_saved", "index": index,
                                          "elapsed_s": result["frames"][0]["elapsed_since_stream_start_s"],
                                          "mean_dn": [r["mean_dn"] for r in result["frames"]],
                                          "at_254_255_fraction": [r["at_254_255_fraction"] for r in result["frames"]]}), flush=True)
                        index += 1
                        pending = []
                        # Camera stayed streaming during disk I/O. Discard queued old frames before draining again.
                        stream.flush_queue()
                        write_json(manifest, state)
            if now - last_status >= 10:
                state.update(elapsed_since_stream_start_s=now - started, heartbeat_at_utc=utc())
                write_json(manifest, state)
                last_status = now
            if now - started > times[-1] + 60:
                raise RuntimeError("Final sample exceeded its deadline by 60 seconds")
        else:
            state["status"] = "complete"
    except KeyboardInterrupt:
        state["status"] = "stopped"
    except Exception as exc:
        failure = exc
        state.update(status="failed", error=str(exc))
    finally:
        if camera is not None:
            if streaming:
                try:
                    camera.stream_off()
                except Exception as exc:
                    cleanup_errors.append(f"stream_off: {exc}")
            for name in reversed(changed):
                try:
                    getattr(camera, name).set(scalar(original[name]))
                except Exception as exc:
                    cleanup_errors.append(f"restore {name}: {exc}")
            try:
                after = settings(camera)
                state["restored_settings"] = after
                state["settings_restored"] = bool(original) and after == original
                if original and after != original:
                    cleanup_errors.append("Camera settings differ from original after restoration")
            except Exception as exc:
                cleanup_errors.append(f"restoration readback: {exc}")
            try:
                camera.close_device()
                state["camera_released"] = True
            except Exception as exc:
                cleanup_errors.append(f"close_device: {exc}")
        # Preserve early evidence even if STOP/Ctrl+C/failure interrupts a burst.
        # A failed write may already have created its directory: do not overwrite it.
        if pending:
            if not (output / f"sample_{index:04d}").exists():
                try:
                    partial = save_burst(output, index, pending, times[index], effective,
                                         state.get("initial_telemetry", {}), complete=False)
                    with (output / "samples.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(partial, allow_nan=False) + "\n")
                    state["partial_sample"] = partial
                    state["saved_raw_frames"] += len(pending)
                except Exception as exc:
                    cleanup_errors.append(f"save interrupted burst: {exc}")
            else:
                state["uncommitted_burst"] = {"index": index, "received_frames": len(pending),
                                               "note": "Inspect existing sample directory; write was not committed"}
        state["finished_at_utc"] = utc()
        if cleanup_errors:
            state.update(status="failed", cleanup_errors=cleanup_errors)
        write_json(manifest, state)
    print(json.dumps({"event": "finished", "status": state["status"], "output": str(output),
                      "saved_samples": state["saved_samples"], "camera_released": state["camera_released"]}), flush=True)
    if failure is not None:
        raise failure
    if cleanup_errors:
        raise RuntimeError("; ".join(cleanup_errors))
    return state


def load_galaxy(sdk):
    # Match existing Windows capture scripts; keep DLL handles alive for the whole stream.
    directories = [sdk / "APIDll/Win64", sdk / "GenICam/bin/Win64_x64", sdk / "GenTL/Win64"]
    handles = [os.add_dll_directory(str(p)) for p in directories if p.is_dir()]
    os.environ["PATH"] = os.pathsep.join(map(str, directories)) + os.pathsep + os.environ.get("PATH", "")
    sys.path.insert(0, str(sdk / "Development/Samples/Python"))
    try:
        import numpy.compat  # noqa: F401
    except ModuleNotFoundError:
        shim = types.ModuleType("numpy.compat")
        shim.long = int
        sys.modules["numpy.compat"] = shim
    import gxipy as gx
    return gx.DeviceManager(), handles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "capture", "status"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--serial", default="MAE26070011")
    parser.add_argument("--duration-minutes", type=float, default=300)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--exposure-ms", type=float, default=20)
    parser.add_argument("--gain-db", type=float, default=0)
    parser.add_argument("--black-level", type=float, help="SDK BlackLevel units; omitted means retain current value")
    parser.add_argument("--power-on-utc", help="User-observed ISO8601 time with timezone; never inferred from device ticks")
    parser.add_argument("--aperture-label", default="fully open; ring F1.4 (manual, not measured)")
    parser.add_argument("--focus-note", default="unchanged; absolute ring position not recorded")
    parser.add_argument("--assembly-note", default="not moved during this time series; earlier history not inferred")
    parser.add_argument("--stdout-log", type=Path, help="Exclusive new log file for a detached process")
    parser.add_argument("--stderr-log", type=Path, help="Exclusive new error log file for a detached process")
    parser.add_argument("--sdk-root", type=Path, default=Path("C:/Program Files/Daheng Imaging/GalaxySDK"))
    args = parser.parse_args()
    if args.command == "status":
        if args.output is None:
            parser.error("status requires --output")
        print((args.output / "capture_manifest.json").read_text(encoding="utf-8"))
        return
    if args.frames < 1 or not math.isfinite(args.exposure_ms) or args.exposure_ms <= 0:
        parser.error("frames and exposure must be positive")
    if not math.isfinite(args.gain_db) or (args.black_level is not None and not math.isfinite(args.black_level)):
        parser.error("gain and black level must be finite")
    if args.power_on_utc is not None:
        t = datetime.fromisoformat(args.power_on_utc.replace("Z", "+00:00"))
        if t.utcoffset() is None:
            parser.error("--power-on-utc needs an explicit timezone")
    times = schedule(args.duration_minutes * 60)
    if args.command == "plan":
        print(json.dumps({"duration_minutes": args.duration_minutes, "samples": len(times),
                          "raw_frames": len(times) * args.frames,
                          "raw_gib": len(times) * args.frames * math.prod(SHAPE) / 1024**3,
                          "schedule_elapsed_s": times, "hardware_access": False}, indent=2))
        return
    if args.output is None:
        parser.error("capture requires a new --output directory")
    if args.stdout_log is not None:
        sys.stdout = args.stdout_log.open("x", encoding="utf-8", buffering=1)
    if args.stderr_log is not None:
        sys.stderr = args.stderr_log.open("x", encoding="utf-8", buffering=1)
    manager, dll_handles = load_galaxy(args.sdk_root)
    capture(args, manager)


if __name__ == "__main__":
    main()
