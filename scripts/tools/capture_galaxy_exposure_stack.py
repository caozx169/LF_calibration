"""Capture paired white/dark exposure stacks as native Bayer RAW on Windows.

Run inside a conda environment with numpy and OpenCV. Galaxy's own Python
wrapper is loaded from the installed SDK; settings are restored before exit.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def number(value):
    return value[0] if isinstance(value, (tuple, list)) else value


def write_image(path: Path, image: np.ndarray, compression: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_TIFF_COMPRESSION, compression]):
        raise RuntimeError(f"Could not write {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--kind", choices=["white", "dark"], required=True)
    parser.add_argument("--source-label", required=True)
    parser.add_argument("--serial", default="MAE26070011")
    parser.add_argument("--gain-db", type=float, default=0)
    parser.add_argument("--exposures-ms", type=float, nargs="+", required=True)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--reference-ms", type=float, default=80)
    parser.add_argument("--reference-frames", type=int, default=4)
    parser.add_argument("--sdk-root", type=Path, default=Path(r"C:\Program Files\Daheng Imaging\GalaxySDK"))
    args = parser.parse_args()
    if args.frames < 2 or args.reference_frames < 2:
        raise ValueError("At least two frames are required for temporal variance")
    if any(t <= 0 for t in args.exposures_ms) or len(set(args.exposures_ms)) != len(args.exposures_ms):
        raise ValueError("Exposure times must be distinct and positive")
    sys.stdout.reconfigure(encoding="utf-8")
    directories = [args.sdk_root / "APIDll" / "Win64", args.sdk_root / "GenICam" / "bin" / "Win64_x64",
                   args.sdk_root / "GenTL" / "Win64"]
    dll_handles = [os.add_dll_directory(str(path)) for path in directories if path.is_dir()]
    os.environ["PATH"] = ";".join(map(str, directories)) + ";" + os.environ.get("PATH", "")
    sys.path.insert(0, str(args.sdk_root / "Development" / "Samples" / "Python"))
    try:
        import numpy.compat
    except ModuleNotFoundError:
        shim = types.ModuleType("numpy.compat")
        shim.long = int
        sys.modules["numpy.compat"] = shim
    import gxipy as gx
    from gxipy.gxidef import GxAcquisitionModeEntry, GxSwitchEntry, GxTriggerSourceEntry

    folder = args.output_root / f"{args.source_label}_gain{args.gain_db:g}_{datetime.now():%Y%m%d_%H%M%S}"
    folder.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "capturing", "kind": args.kind, "source_label": args.source_label,
                "serial": args.serial, "gain_db_requested": args.gain_db, "native_orientation": True,
                "raw_processing": "none; uint8 sensor Bayer array; lossless LZW TIFF",
                "mean_and_variance_units": "DN and DN^2; arithmetic mean and unbiased sample variance",
                "folder": str(folder), "requested_exposures_ms": args.exposures_ms,
                "frames_per_level": args.frames, "levels": [], "references": [], "camera_released": False}
    camera = None
    streaming = False
    original = {}

    def save_manifest():
        (folder / "capture_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    try:
        manager = gx.DeviceManager()
        count, devices = manager.update_all_device_list()
        manifest["enumerated_devices"] = devices
        camera = manager.open_device_by_sn(args.serial)
        names = ["ExposureTime", "Gain", "AcquisitionMode", "TriggerMode", "TriggerSource",
                 "ExposureAuto", "GainAuto", "BalanceWhiteAuto", "GammaEnable"]
        original = {name: number(getattr(camera, name).get()) for name in names}
        manifest["original_settings"] = original.copy()
        camera.ExposureAuto.set(0)
        camera.GainAuto.set(0)
        camera.BalanceWhiteAuto.set(0)
        camera.GammaEnable.set(False)
        camera.Gain.set(args.gain_db)
        camera.AcquisitionMode.set(GxAcquisitionModeEntry.CONTINUOUS)
        camera.TriggerMode.set(GxSwitchEntry.ON)
        camera.TriggerSource.set(GxTriggerSourceEntry.SOFTWARE)
        manifest["gain_db_actual"] = camera.Gain.get()
        manifest["features"] = {name: getattr(camera, name).get() for name in
                                ["DeviceModelName", "DeviceSerialNumber", "Width", "Height", "OffsetX", "OffsetY",
                                 "PixelFormat", "BinningHorizontal", "BinningVertical", "DecimationHorizontal",
                                 "DecimationVertical", "ReverseX", "ReverseY"]}
        camera.stream_on()
        streaming = True

        def frame_at(exposure_us):
            camera.TriggerSoftware.send_command()
            frame = camera.data_stream[0].get_image(timeout=max(3000, int(exposure_us / 1000) + 2000))
            if frame is None or frame.get_status() != 0:
                raise RuntimeError("No complete RAW frame received")
            raw = frame.get_numpy_array().copy()
            if raw.ndim != 2 or raw.dtype != np.uint8:
                raise ValueError("This protocol expects a two-dimensional native 8-bit RAW")
            return raw, frame

        def block(exposure_ms, frames, label, reference=False):
            started = time.perf_counter()
            camera.ExposureTime.set(exposure_ms * 1000)
            actual_us = camera.ExposureTime.get()
            frame_at(actual_us)  # Discard one triggered frame after each setting change.
            total = square_total = None
            records = []
            raw_folder = folder / "raw" / label
            for index in range(frames):
                raw, frame = frame_at(actual_us)
                if total is None:
                    total = np.zeros(raw.shape, np.uint32)
                    square_total = np.zeros(raw.shape, np.uint32)
                values = raw.astype(np.uint32)
                total += values
                square_total += values * values
                path = raw_folder / f"frame_{index:03d}.tif"
                write_image(path, raw, 5)
                if index == 0 and not np.array_equal(cv2.imread(str(path), cv2.IMREAD_UNCHANGED), raw):
                    raise RuntimeError("RAW TIFF round trip changed sensor pixels")
                records.append({"path": str(path), "frame_id": frame.get_frame_id(), "timestamp": frame.get_timestamp(),
                                "mean_dn": float(raw.mean()), "saturation_fraction": float((raw == 255).mean()),
                                "zero_fraction": float((raw == 0).mean())})
            mean = (total.astype(np.float64) / frames).astype(np.float32)
            variance = ((square_total.astype(np.float64) - total.astype(np.float64) ** 2 / frames) / (frames - 1)).astype(np.float32)
            variance = np.maximum(variance, 0)
            stem = f"{actual_us / 1000:.6f}".rstrip("0").rstrip(".")
            mean_path = folder / ("reference_mean" if reference else "mean") / (label + ".tif" if reference else stem + ".tif")
            variance_path = folder / ("reference_variance" if reference else "variance") / (label + ".tif" if reference else stem + ".tif")
            write_image(mean_path, mean, 1)
            write_image(variance_path, variance, 1)
            if not np.array_equal(cv2.imread(str(mean_path), cv2.IMREAD_UNCHANGED), mean):
                raise RuntimeError("Mean TIFF round trip changed floating point values")
            sigma = np.sqrt(variance)
            row = {"label": label, "requested_exposure_ms": exposure_ms, "actual_exposure_ms": actual_us / 1000,
                   "frames": records, "mean_path": str(mean_path), "variance_path": str(variance_path),
                   "mean_dn": float(mean.mean()), "mean_percentiles": [float(v) for v in np.percentile(mean, [1, 50, 90, 99, 99.9])],
                   "temporal_sigma_dn_percentiles": [float(v) for v in np.percentile(sigma, [50, 90, 99])],
                   "max_frame_saturation_fraction": max(item["saturation_fraction"] for item in records),
                   "frame_global_mean_relative_range": (max(item["mean_dn"] for item in records) - min(item["mean_dn"] for item in records)) / max(float(mean.mean()), 1e-6),
                   "duration_seconds": time.perf_counter() - started}
            manifest["references" if reference else "levels"].append(row)
            save_manifest()
            print(json.dumps({"event": "reference" if reference else "exposure", "label": label,
                              "exposure_ms": row["actual_exposure_ms"], "frames": frames,
                              "p50_p99": [row["mean_percentiles"][1], row["mean_percentiles"][3]],
                              "max_saturation_fraction": row["max_frame_saturation_fraction"]}), flush=True)

        save_manifest()
        print(json.dumps({"event": "started", "folder": str(folder), "gain_db": manifest["gain_db_actual"]}), flush=True)
        block(args.reference_ms, args.reference_frames, "reference_start", True)
        middle = len(args.exposures_ms) // 2
        for index, exposure in enumerate(args.exposures_ms):
            block(exposure, args.frames, f"exp_{index:02d}_{exposure:g}ms")
            if index == middle:
                block(args.reference_ms, args.reference_frames, "reference_middle", True)
        block(args.reference_ms, args.reference_frames, "reference_end", True)
        reference_means = [item["mean_dn"] for item in manifest["references"]]
        manifest["reference_mean_relative_range"] = (max(reference_means) - min(reference_means)) / max(float(np.mean(reference_means)), 1e-6)
        manifest["total_saved_raw_frames"] = sum(len(item["frames"]) for item in manifest["levels"] + manifest["references"])
        manifest["status"] = "complete"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        raise
    finally:
        if camera is not None:
            try:
                if streaming:
                    camera.stream_off()
                for name in ["ExposureTime", "Gain", "AcquisitionMode", "TriggerSource", "TriggerMode",
                             "GammaEnable", "BalanceWhiteAuto", "ExposureAuto", "GainAuto"]:
                    if name in original:
                        getattr(camera, name).set(original[name])
                manifest["settings_restored"] = True
            except Exception as exc:
                manifest["restoration_error"] = str(exc)
                manifest["status"] = "failed"
                raise
            finally:
                camera.close_device()
                manifest["camera_released"] = True
        save_manifest()
    print(json.dumps({"event": "complete", "folder": str(folder), "status": manifest["status"],
                      "total_saved_raw_frames": manifest["total_saved_raw_frames"],
                      "reference_mean_relative_range": manifest["reference_mean_relative_range"],
                      "settings_restored": manifest.get("settings_restored", False),
                      "camera_released": manifest["camera_released"]}), flush=True)


if __name__ == "__main__":
    main()
