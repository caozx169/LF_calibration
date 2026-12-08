"""Lazy Daheng GalaxySDK loader, camera backends, profiles, and stream worker."""

from __future__ import annotations

import dataclasses
import math
import os
import pathlib
import queue
import sys
import threading
import time
import types
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

import numpy as np

DEFAULT_SDK_ROOT = pathlib.Path(r"C:\Program Files\Daheng Imaging\GalaxySDK")
_DLL_DIR_HANDLES: list[Any] = []
_ADDED_DLL_DIRS: set[str] = set()
_SDK_LOCK = threading.Lock()

GX_PIXEL_FORMAT_MONO8 = 0x01080001
GX_PIXEL_FORMAT_BAYER_RG8 = 0x01080009
GX_PIXEL_FORMAT_MONO12 = 0x01100005
GX_AUTO_OFF = 0
GX_SWITCH_OFF = 0
GX_SWITCH_ON = 1
GX_TRIGGER_SOURCE_SOFTWARE = 0
GX_ACQUISITION_MODE_CONTINUOUS = 2
GX_DS_BUFFER_NEWEST_ONLY = 3

MARS_MLA_SN_MAP: dict[int, str] = {
    9: "CFR24070002",
    13: "CFR24070004",
}

_PIXEL_FORMAT_NAME_TO_INT: dict[str, int] = {
    "MONO8": GX_PIXEL_FORMAT_MONO8,
    "BAYERRG8": GX_PIXEL_FORMAT_BAYER_RG8,
    "BAYER_RG8": GX_PIXEL_FORMAT_BAYER_RG8,
    "MONO12": GX_PIXEL_FORMAT_MONO12,
}


def scalar_value(val: Any) -> Any:
    """Return the numeric/primary value from a gxipy ``(code, name)`` tuple or scalar."""
    if isinstance(val, (tuple, list)) and len(val) > 0:
        return val[0]
    return val


def resolve_mars_serial(
    *,
    serial: str | None = None,
    mla_block: int | None = None,
    rig_cfg: dict[str, Any] | None = None,
) -> str | None:
    """Resolve expected MARS-6500 serial from explicit override, MLA pitch, or rig config."""
    if serial is not None and str(serial).strip() != "":
        return str(serial).strip()

    cam_cfg = (rig_cfg or {}).get("camera") or {}
    cfg_sn = str(cam_cfg.get("serial") or cam_cfg.get("sn") or "").strip()
    cfg_mla = cam_cfg.get("mla_block_p")

    if mla_block is not None:
        mla_int = int(mla_block)
        mapped = MARS_MLA_SN_MAP.get(mla_int)
        if cfg_sn:
            if cfg_mla is not None and int(cfg_mla) == mla_int:
                return cfg_sn
            if cfg_mla is None and cfg_sn not in MARS_MLA_SN_MAP.values():
                return cfg_sn
        if mapped:
            return mapped

    if cfg_sn:
        return cfg_sn
    if cfg_mla is not None:
        return MARS_MLA_SN_MAP.get(int(cfg_mla))
    return None


def load_gxipy(sdk_root: str | os.PathLike[str] | None = None) -> Any:
    """Lazily configure GalaxySDK DLL directories, NumPy compat shim, and import ``gxipy``.

    Never called on module import, ``--help``, or ``mock=True``.
    """
    with _SDK_LOCK:
        root = pathlib.Path(sdk_root) if sdk_root is not None else DEFAULT_SDK_ROOT
        if "gxipy" not in sys.modules:
            genicam_env = os.environ.get("GALAXY_GENICAM_ROOT", "").strip()
            if not genicam_env:
                cand = root / "GenICam"
                if cand.is_dir():
                    os.environ["GALAXY_GENICAM_ROOT"] = str(cand)
                else:
                    raise RuntimeError(
                        f"GALAXY_GENICAM_ROOT is not set and could not be resolved under {cand}"
                    )

        dll_dirs = [
            root / "APIDll" / "Win64",
            root / "GenICam" / "bin" / "Win64_x64",
            root / "GenTL" / "Win64",
        ]
        path_entries = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
        for d in dll_dirs:
            if d.is_dir():
                d_str = str(d)
                if d_str not in _ADDED_DLL_DIRS and hasattr(os, "add_dll_directory"):
                    _DLL_DIR_HANDLES.append(os.add_dll_directory(d_str))
                    _ADDED_DLL_DIRS.add(d_str)
                if d_str not in path_entries:
                    path_entries.insert(0, d_str)
        os.environ["PATH"] = os.pathsep.join(path_entries)

        py_samples = root / "Development" / "Samples" / "Python"
        if py_samples.is_dir():
            py_str = str(py_samples)
            if py_str not in sys.path:
                sys.path.insert(0, py_str)

        compat_mod = sys.modules.get("numpy.compat")
        if compat_mod is None:
            try:
                import numpy.compat as compat_mod  # type: ignore
            except ModuleNotFoundError:
                compat_mod = types.ModuleType("numpy.compat")
                sys.modules["numpy.compat"] = compat_mod
        if not hasattr(compat_mod, "long"):
            compat_mod.long = int

        try:
            import gxipy as gx  # type: ignore
        except (ImportError, KeyError, OSError) as exc:
            raise RuntimeError(f"gxipy SDK is not installed or failed to load: {exc}") from exc
        return gx


@dataclasses.dataclass(slots=True)
class FrameResult:
    data: np.ndarray | None
    status: int | None
    frame_id: int | None
    device_ticks: int | None
    host_monotonic_ns: int
    host_wall_s: float
    is_timeout: bool
    is_incomplete: bool


@runtime_checkable
class CameraBackend(Protocol):
    def enumerate_devices(self, timeout_ms: int = 2000) -> list[dict[str, Any]]: ...
    def open(
        self,
        *,
        serial: str | None = None,
        index: int | None = None,
        model_contains: str | None = None,
        allow_index_fallback: bool = False,
        force_ip: str | None = None,
        netmask: str = "255.255.255.0",
        gateway: str = "0.0.0.0",
    ) -> dict[str, Any]: ...
    def close(self) -> None: ...
    def stream_on(self) -> None: ...
    def stream_off(self) -> None: ...
    def configure_stream_buffers(self, *, buffer_count: int = 2, newest_only: bool = True) -> None: ...
    def set_trigger_mode(self, mode: str = "continuous") -> None: ...
    def trigger_software(self) -> None: ...
    def get_image(self, timeout_ms: int = 2000) -> FrameResult: ...
    def flush_queue(self) -> None: ...
    def is_implemented(self, name: str) -> bool: ...
    def get_feature(self, name: str) -> Any: ...
    def set_feature(self, name: str, value: Any) -> None: ...
    def get_feature_range(self, name: str) -> dict[str, Any] | None: ...
    def read_temps(self) -> dict[str, Any]: ...
    def set_tec(self, enable: bool, target_c: float = 0.0) -> tuple[bool, str]: ...


def _select_device_from_list(
    devices: list[dict[str, Any]],
    *,
    serial: str | None = None,
    index: int | None = None,
    model_contains: str | None = None,
    allow_index_fallback: bool = False,
) -> dict[str, Any]:
    if not devices:
        raise RuntimeError("No Daheng camera detected")

    if serial is not None and str(serial).strip() != "":
        target_sn = str(serial).strip()
        matches = [d for d in devices if str(d.get("sn", "") or "").strip() == target_sn]
        if len(matches) == 0:
            detected = [d.get("sn") for d in devices]
            raise RuntimeError(f"Camera serial {target_sn!r} not found (detected: {detected})")
        if len(matches) > 1:
            raise RuntimeError(f"Camera serial {target_sn!r} matched {len(matches)} devices; expected unique match")
        return matches[0]

    if model_contains:
        needle = str(model_contains).upper()
        matches = [d for d in devices if needle in str(d.get("model_name", "") or "").upper()]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            sns = [str(d.get("sn", "") or d.get("index", "?")) for d in matches]
            raise RuntimeError(
                f"Multiple cameras ({len(matches)}) match model {model_contains!r} "
                f"(SNs: {sns}); specify an explicit serial (--sn)"
            )
        if not allow_index_fallback:
            raise RuntimeError(f"No camera matching model {model_contains!r} found")

    if index is not None:
        idx = int(index)
        by_idx = [d for d in devices if d.get("index") == idx]
        if by_idx:
            return by_idx[0]
        if 1 <= idx <= len(devices):
            return devices[idx - 1]
        raise RuntimeError(f"Camera index {idx} out of range (detected {len(devices)} devices)")

    if allow_index_fallback:
        return devices[0]
    raise RuntimeError("Camera selection requires 'serial', 'model_contains', or 'allow_index_fallback=True'")


class DahengCameraBackend:
    """Real GalaxySDK ``gxipy`` camera backend."""

    def __init__(self, sdk_root: str | os.PathLike[str] | None = None):
        self.sdk_root = pathlib.Path(sdk_root) if sdk_root is not None else None
        self._gx: Any = None
        self._dm: Any = None
        self._cam: Any = None
        self._streaming = False

    def _ensure_sdk(self) -> Any:
        if self._gx is None:
            self._gx = load_gxipy(self.sdk_root)
        if self._dm is None:
            self._dm = self._gx.DeviceManager()
        return self._gx

    def enumerate_devices(self, timeout_ms: int = 2000) -> list[dict[str, Any]]:
        self._ensure_sdk()
        if hasattr(self._dm, "update_all_device_list"):
            _, devices = self._dm.update_all_device_list(int(timeout_ms))
        else:
            _, devices = self._dm.update_device_list()
        return list(devices or [])

    def open(
        self,
        *,
        serial: str | None = None,
        index: int | None = None,
        model_contains: str | None = None,
        allow_index_fallback: bool = False,
        force_ip: str | None = None,
        netmask: str = "255.255.255.0",
        gateway: str = "0.0.0.0",
    ) -> dict[str, Any]:
        self._ensure_sdk()
        devices = self.enumerate_devices()
        chosen = _select_device_from_list(
            devices,
            serial=serial,
            index=index,
            model_contains=model_contains,
            allow_index_fallback=allow_index_fallback,
        )
        if force_ip is not None and str(force_ip).strip() != "":
            target_ip = str(force_ip).strip()
            parts = target_ip.split(".")
            subnet_prefix = ".".join(parts[:3]) + "." if len(parts) == 4 else target_ip
            cur_ip = str(chosen.get("ip", "") or "").strip()
            mac = chosen.get("mac")
            if mac and hasattr(self._dm, "gige_force_ip") and (
                cur_ip.startswith("169.254.") or not cur_ip.startswith(subnet_prefix)
            ):
                self._dm.gige_force_ip(mac, target_ip, str(netmask), str(gateway))
                time.sleep(1.0)
                devices = self.enumerate_devices()
                chosen = _select_device_from_list(
                    devices,
                    serial=serial,
                    index=index,
                    model_contains=model_contains,
                    allow_index_fallback=allow_index_fallback,
                )
        sn = str(chosen.get("sn", "") or "").strip()
        if serial is not None and str(serial).strip() != "":
            self._cam = self._dm.open_device_by_sn(str(serial).strip())
        elif sn:
            self._cam = self._dm.open_device_by_sn(sn)
        else:
            dev_idx = int(chosen.get("index", index or 1))
            self._cam = self._dm.open_device_by_index(dev_idx)

        info = dict(chosen)
        for feat, key in (("DeviceSerialNumber", "sn"), ("DeviceModelName", "model_name")):
            if self.is_implemented(feat):
                try:
                    info[key] = str(self.get_feature(feat))
                except Exception:
                    pass
        if self.is_implemented("Width"):
            info["width"] = int(self.get_feature("Width"))
        if self.is_implemented("Height"):
            info["height"] = int(self.get_feature("Height"))
        return info

    def close(self) -> None:
        cam = self._cam
        if cam is None:
            return
        try:
            if self._streaming:
                try:
                    cam.stream_off()
                except Exception:
                    pass
                self._streaming = False
            cam.close_device()
        finally:
            self._cam = None

    def stream_on(self) -> None:
        if self._cam is None:
            raise RuntimeError("Camera is not open")
        self._cam.stream_on()
        self._streaming = True

    def stream_off(self) -> None:
        if self._cam is None:
            return
        try:
            self._cam.stream_off()
        finally:
            self._streaming = False

    def configure_stream_buffers(self, *, buffer_count: int = 2, newest_only: bool = True) -> None:
        if self._cam is None:
            raise RuntimeError("Camera is not open")
        gx = self._ensure_sdk()
        ds = self._cam.data_stream[0]
        if hasattr(ds, "set_acquisition_buffer_number"):
            ds.set_acquisition_buffer_number(int(buffer_count))
        if newest_only and hasattr(ds, "StreamBufferHandlingMode"):
            feat = ds.StreamBufferHandlingMode
            if not hasattr(feat, "is_implemented") or feat.is_implemented():
                handling_enum = getattr(gx, "GxDSStreamBufferHandlingModeEntry", None) or getattr(
                    gx, "GxStreamBufferHandlingModeEntry", None
                )
                newest_val = (
                    int(getattr(handling_enum, "NEWEST_ONLY", GX_DS_BUFFER_NEWEST_ONLY))
                    if handling_enum is not None
                    else GX_DS_BUFFER_NEWEST_ONLY
                )
                feat.set(newest_val)

    def set_trigger_mode(self, mode: str = "continuous") -> None:
        if self._cam is None:
            raise RuntimeError("Camera is not open")
        gx = self._ensure_sdk()
        m = str(mode).lower()
        if m == "continuous":
            if self.is_implemented("AcquisitionMode"):
                self.set_feature("AcquisitionMode", gx.GxAcquisitionModeEntry.CONTINUOUS)
            if self.is_implemented("TriggerMode"):
                self.set_feature("TriggerMode", gx.GxSwitchEntry.OFF)
        elif m in ("software", "software_trigger"):
            if self.is_implemented("AcquisitionMode"):
                self.set_feature("AcquisitionMode", gx.GxAcquisitionModeEntry.CONTINUOUS)
            if self.is_implemented("TriggerMode"):
                self.set_feature("TriggerMode", gx.GxSwitchEntry.ON)
            if self.is_implemented("TriggerSource"):
                self.set_feature("TriggerSource", gx.GxTriggerSourceEntry.SOFTWARE)
        else:
            raise ValueError(f"Unsupported trigger_mode: {mode!r}")

    def trigger_software(self) -> None:
        if self._cam is None:
            raise RuntimeError("Camera is not open")
        self._cam.TriggerSoftware.send_command()

    def get_image(self, timeout_ms: int = 2000) -> FrameResult:
        if self._cam is None:
            raise RuntimeError("Camera is not open")
        raw = self._cam.data_stream[0].get_image(timeout=int(timeout_ms))
        mono_ns = time.monotonic_ns()
        wall_s = time.time()
        if raw is None:
            return FrameResult(
                data=None,
                status=None,
                frame_id=None,
                device_ticks=None,
                host_monotonic_ns=mono_ns,
                host_wall_s=wall_s,
                is_timeout=True,
                is_incomplete=False,
            )
        status = int(raw.get_status())
        frame_id = int(raw.get_frame_id()) if hasattr(raw, "get_frame_id") else None
        ticks = int(raw.get_timestamp()) if hasattr(raw, "get_timestamp") else None
        if status != 0:
            return FrameResult(
                data=None,
                status=status,
                frame_id=frame_id,
                device_ticks=ticks,
                host_monotonic_ns=mono_ns,
                host_wall_s=wall_s,
                is_timeout=False,
                is_incomplete=True,
            )
        arr = raw.get_numpy_array()
        if arr is None:
            return FrameResult(
                data=None,
                status=status,
                frame_id=frame_id,
                device_ticks=ticks,
                host_monotonic_ns=mono_ns,
                host_wall_s=wall_s,
                is_timeout=False,
                is_incomplete=True,
            )
        return FrameResult(
            data=arr,
            status=status,
            frame_id=frame_id,
            device_ticks=ticks,
            host_monotonic_ns=mono_ns,
            host_wall_s=wall_s,
            is_timeout=False,
            is_incomplete=False,
        )

    def flush_queue(self) -> None:
        if self._cam is None:
            return
        ds = self._cam.data_stream[0]
        if hasattr(ds, "flush_queue"):
            ds.flush_queue()

    def is_implemented(self, name: str) -> bool:
        if self._cam is None:
            return False
        feat = getattr(self._cam, name, None)
        return bool(feat is not None and feat.is_implemented())

    def get_feature(self, name: str) -> Any:
        if self._cam is None:
            raise RuntimeError("Camera is not open")
        feat = getattr(self._cam, name, None)
        if feat is None or not feat.is_implemented():
            raise RuntimeError(f"Camera feature {name!r} is not implemented")
        return feat.get()

    def set_feature(self, name: str, value: Any) -> None:
        if self._cam is None:
            raise RuntimeError("Camera is not open")
        feat = getattr(self._cam, name, None)
        if feat is None or not feat.is_implemented():
            raise RuntimeError(f"Camera feature {name!r} is not implemented")
        feat.set(_coerce_feature_value(name, value, feat=feat, gx_mod=self._gx))

    def get_feature_range(self, name: str) -> dict[str, Any] | None:
        if self._cam is None:
            return None
        feat = getattr(self._cam, name, None)
        if feat is None or not feat.is_implemented() or not hasattr(feat, "get_range"):
            return None
        rng = feat.get_range()
        return rng if isinstance(rng, dict) else None

    def read_temps(self) -> dict[str, Any]:
        return _read_gxipy_temps(self._cam, self._gx)

    def set_tec(self, enable: bool, target_c: float = 0.0) -> tuple[bool, str]:
        return _set_gxipy_tec(self._cam, enable=enable, target_c=target_c, gx_mod=self._gx)


def _read_gxipy_temps(cam: Any, gx_mod: Any = None) -> dict[str, Any]:
    """Read temperatures & true BOOL_TEC_ENABLE on a raw gxipy device, restoring selector."""
    out: dict[str, Any] = {
        "sensor_temp_c": None,
        "mainboard_temp_c": None,
        "temperatures": {},
        "tec_enable": None,
        "tec_target_c": None,
        "fan_enable": None,
    }
    if cam is None:
        return out
    if gx_mod is None:
        try:
            gx_mod = load_gxipy()
        except Exception:
            gx_mod = None

    try:
        if hasattr(cam, "DeviceTemperatureSelector") and cam.DeviceTemperatureSelector.is_implemented():
            orig_sel = None
            try:
                if cam.DeviceTemperatureSelector.is_readable():
                    orig_sel = cam.DeviceTemperatureSelector.get()
            except Exception:
                orig_sel = None

            try:
                rng = cam.DeviceTemperatureSelector.get_range()
                entries: list[tuple[str, int]] = []
                if isinstance(rng, dict):
                    for k, v in rng.items():
                        if isinstance(v, int):
                            entries.append((str(k), v))
                        elif isinstance(k, int):
                            entries.append((str(v), k))
                if not entries:
                    entries = [("Sensor", 1), ("Mainboard", 2)]
                for name, code in entries:
                    try:
                        cam.DeviceTemperatureSelector.set(code)
                        if cam.DeviceTemperature.is_implemented() and cam.DeviceTemperature.is_readable():
                            val = round(float(cam.DeviceTemperature.get()), 3)
                            out["temperatures"][name] = val
                            low = name.lower()
                            if "sensor" in low or code == 1:
                                out["sensor_temp_c"] = val
                            elif "mainboard" in low or "board" in low or code == 2:
                                out["mainboard_temp_c"] = val
                    except Exception:
                        pass
            finally:
                if orig_sel is not None:
                    try:
                        cam.DeviceTemperatureSelector.set(scalar_value(orig_sel))
                    except Exception:
                        pass
        elif hasattr(cam, "DeviceTemperature") and cam.DeviceTemperature.is_implemented():
            val = round(float(cam.DeviceTemperature.get()), 3)
            out["temperatures"]["Default"] = val
            out["sensor_temp_c"] = val
    except Exception:
        pass

    try:
        dev_handle = getattr(cam, "_Device__dev_handle", None)
        if (
            dev_handle is not None
            and gx_mod is not None
            and hasattr(gx_mod, "BoolFeature")
            and hasattr(gx_mod.GxFeatureID, "BOOL_TEC_ENABLE")
        ):
            true_tec = gx_mod.BoolFeature(dev_handle, gx_mod.GxFeatureID.BOOL_TEC_ENABLE)
            if true_tec.is_implemented() and true_tec.is_readable():
                out["tec_enable"] = bool(true_tec.get())
    except Exception:
        pass

    if out["tec_enable"] is None:
        try:
            feat_ctrl = getattr(cam, "_Device__remote_device_feature_control", None)
            if feat_ctrl is not None and feat_ctrl.is_implemented("TecEnable"):
                out["tec_enable"] = bool(feat_ctrl.get_bool_feature("TecEnable").get())
        except Exception:
            pass

    try:
        if hasattr(cam, "TecTargetTemperature") and cam.TecTargetTemperature.is_implemented():
            if cam.TecTargetTemperature.is_readable():
                out["tec_target_c"] = round(float(cam.TecTargetTemperature.get()), 2)
    except Exception:
        pass

    try:
        if hasattr(cam, "FanEnable") and cam.FanEnable.is_implemented():
            if cam.FanEnable.is_readable():
                out["fan_enable"] = bool(cam.FanEnable.get())
    except Exception:
        pass

    return out


def _set_gxipy_tec(
    cam: Any,
    *,
    enable: bool = True,
    target_c: float = 0.0,
    gx_mod: Any = None,
) -> tuple[bool, str]:
    if cam is None:
        return False, "Camera not connected"
    if gx_mod is None:
        try:
            gx_mod = load_gxipy()
        except Exception as exc:
            return False, f"gxipy SDK unavailable: {exc}"
    try:
        dev_handle = getattr(cam, "_Device__dev_handle", None)
        if dev_handle is None:
            return False, "Missing device handle"
        true_tec = gx_mod.BoolFeature(dev_handle, gx_mod.GxFeatureID.BOOL_TEC_ENABLE)
        if not true_tec.is_implemented():
            return False, "TEC not implemented on this camera"
        desired_enable = bool(enable)
        true_tec.set(desired_enable)
        if true_tec.is_readable():
            actual_enable = bool(true_tec.get())
            if actual_enable != desired_enable:
                return False, f"TEC enable verification failed: got {actual_enable}, expected {desired_enable}"

        if hasattr(cam, "TecTargetTemperature") and cam.TecTargetTemperature.is_implemented():
            if cam.TecTargetTemperature.is_writable():
                desired_target = float(target_c)
                cam.TecTargetTemperature.set(desired_target)
                if cam.TecTargetTemperature.is_readable():
                    actual_target = float(cam.TecTargetTemperature.get())
                    if abs(actual_target - desired_target) > 0.5:
                        return (
                            False,
                            f"TEC target verification failed: got {actual_target}, expected {desired_target}",
                        )
        return True, ""
    except Exception as exc:
        return False, str(exc)


def read_camera_temps(cam: Any, gx_mod: Any = None) -> dict[str, Any]:
    """Read temperature & TEC telemetry via ``CameraBackend`` or raw ``gxipy`` device."""
    if cam is None:
        return {
            "sensor_temp_c": None,
            "mainboard_temp_c": None,
            "temperatures": {},
            "tec_enable": None,
            "tec_target_c": None,
            "fan_enable": None,
        }
    if isinstance(cam, CameraBackend):
        return cam.read_temps()
    return _read_gxipy_temps(cam, gx_mod=gx_mod)


def set_camera_tec(
    cam: Any,
    enable: bool = True,
    target_c: float = 0.0,
    gx_mod: Any = None,
) -> tuple[bool, str]:
    """Explicitly set & verify TEC enable and target temperature."""
    if cam is None:
        return False, "Camera not connected"
    if isinstance(cam, CameraBackend):
        return cam.set_tec(bool(enable), float(target_c))
    return _set_gxipy_tec(cam, enable=bool(enable), target_c=float(target_c), gx_mod=gx_mod)


class MockCameraBackend:
    """In-memory camera backend supporting Mono12/Mono8/BayerRG8, SN checks, trigger modes, and fault injection."""

    _PX_ENUM = {
        "MONO8": (17301505, "Mono8"),
        "BAYERRG8": (17301513, "BayerRG8"),
        "MONO12": (17825797, "Mono12"),
    }

    def __init__(
        self,
        *,
        devices: list[dict[str, Any]] | None = None,
        pixel_format: str = "Mono12",
        shape: tuple[int, int] = (540, 720),
        initial_features: dict[str, Any] | None = None,
        reusable_buffer: bool = False,
        frame_plan: list[Any] | None = None,
        frame_delay_s: float = 0.0,
        tec_implemented: bool = True,
        fail_tec_verify: bool = False,
    ):
        self._devices = list(devices) if devices is not None else [
            {"index": 1, "sn": "MOCK-CFR24070004", "model_name": "MARS-6500-18GTM-TF (MOCK)"}
        ]
        self.shape = (int(shape[0]), int(shape[1]))
        self.reusable_buffer = bool(reusable_buffer)
        self.frame_plan = list(frame_plan) if frame_plan is not None else []
        self.frame_delay_s = float(frame_delay_s)
        self.tec_implemented = bool(tec_implemented)
        self.fail_tec_verify = bool(fail_tec_verify)

        px_norm = self._PX_ENUM.get(pixel_format.upper(), (17825797, pixel_format))
        h, w = self.shape
        self._features: dict[str, Any] = {
            "DeviceModelName": self._devices[0].get("model_name", "MARS-6500-18GTM-TF (MOCK)") if self._devices else "MOCK",
            "DeviceSerialNumber": self._devices[0].get("sn", "MOCK-000") if self._devices else "MOCK-000",
            "Width": w,
            "Height": h,
            "OffsetX": 0,
            "OffsetY": 0,
            "PixelFormat": px_norm,
            "ExposureTime": 20000.0,
            "ExposureAuto": (0, "Off"),
            "Gain": 0.0,
            "GainAuto": (0, "Off"),
            "BlackLevel": 80.0,
            "BlackLevelAuto": (0, "Off"),
            "BlackLevelSelector": (0, "All"),
            "BalanceWhiteAuto": (0, "Off"),
            "GammaEnable": False,
            "ReverseX": False,
            "ReverseY": False,
            "AcquisitionMode": (2, "Continuous"),
            "AcquisitionFrameRateMode": (1, "On"),
            "TriggerMode": (0, "Off"),
            "TriggerSource": (0, "Software"),
            "BinningHorizontal": 1,
            "BinningVertical": 1,
            "DecimationHorizontal": 1,
            "DecimationVertical": 1,
            "DeviceTemperatureSelector": (1, "Sensor"),
            "DeviceTemperature": 24.5,
            "TecTargetTemperature": 0.0,
            "FanEnable": True,
        }
        if initial_features:
            self._features.update(initial_features)

        self._enum_map: dict[str, dict[Any, tuple[int, str]]] = {
            "PixelFormat": {
                17301505: (17301505, "Mono8"),
                "MONO8": (17301505, "Mono8"),
                17301513: (17301513, "BayerRG8"),
                "BAYERRG8": (17301513, "BayerRG8"),
                17825797: (17825797, "Mono12"),
                "MONO12": (17825797, "Mono12"),
            },
            "ExposureAuto": {0: (0, "Off"), 1: (1, "Once"), 2: (2, "Continuous")},
            "GainAuto": {0: (0, "Off"), 1: (1, "Once"), 2: (2, "Continuous")},
            "BlackLevelAuto": {0: (0, "Off"), 2: (2, "Continuous")},
            "BalanceWhiteAuto": {0: (0, "Off"), 1: (1, "Once"), 2: (2, "Continuous")},
            "AcquisitionMode": {0: (0, "SingleFrame"), 1: (1, "MultiFrame"), 2: (2, "Continuous")},
            "AcquisitionFrameRateMode": {0: (0, "Off"), 1: (1, "On")},
            "TriggerMode": {0: (0, "Off"), 1: (1, "On")},
            "TriggerSource": {0: (0, "Software"), 1: (1, "Line0")},
            "DeviceTemperatureSelector": {1: (1, "Sensor"), 2: (2, "Mainboard")},
        }
        self._ranges: dict[str, dict[str, Any]] = {
            "ExposureTime": {"min": 100.0, "max": 1_000_000.0},
            "DeviceTemperatureSelector": {"Sensor": 1, "Mainboard": 2},
        }
        self._temps_by_selector = {1: 24.5, 2: 31.2}
        self._tec_enable = True

        self.opened = False
        self.closed = False
        self.streaming = False
        self.open_count = 0
        self.close_count = 0
        self.force_ip_calls: list[tuple[str, str, str]] = []
        self.stream_on_count = 0
        self.stream_off_count = 0
        self.flush_count = 0
        self.buffer_count_calls: list[int] = []
        self.newest_only_calls: list[bool] = []
        self.tec_write_count = 0
        self.fan_write_count = 0
        self.temp_selector_writes = 0
        self.software_trigger_count = 0
        self._pending_software_triggers = 0
        self._frame_counter = 0
        self._plan_idx = 0
        self._reusable_arr: np.ndarray | None = None
        self._rng = np.random.default_rng(7)
        self._lock = threading.RLock()

    def enumerate_devices(self, timeout_ms: int = 2000) -> list[dict[str, Any]]:
        return [dict(d) for d in self._devices]

    def open(
        self,
        *,
        serial: str | None = None,
        index: int | None = None,
        model_contains: str | None = None,
        allow_index_fallback: bool = False,
        force_ip: str | None = None,
        netmask: str = "255.255.255.0",
        gateway: str = "0.0.0.0",
    ) -> dict[str, Any]:
        chosen = _select_device_from_list(
            self._devices,
            serial=serial,
            index=index,
            model_contains=model_contains,
            allow_index_fallback=allow_index_fallback,
        )
        with self._lock:
            self.opened = True
            self.closed = False
            self.open_count += 1
            if force_ip:
                self.force_ip_calls.append((str(force_ip), str(netmask), str(gateway)))
            self._features["DeviceSerialNumber"] = chosen.get("sn", self._features["DeviceSerialNumber"])
            self._features["DeviceModelName"] = chosen.get("model_name", self._features["DeviceModelName"])
        return {
            **chosen,
            "width": int(self._features["Width"]),
            "height": int(self._features["Height"]),
        }

    def close(self) -> None:
        with self._lock:
            if self.streaming:
                self.streaming = False
                self.stream_off_count += 1
            self.opened = False
            self.closed = True
            self.close_count += 1

    def stream_on(self) -> None:
        with self._lock:
            if not self.opened:
                raise RuntimeError("Mock camera is not open")
            self.streaming = True
            self.stream_on_count += 1

    def stream_off(self) -> None:
        with self._lock:
            if self.streaming:
                self.streaming = False
                self.stream_off_count += 1

    def configure_stream_buffers(self, *, buffer_count: int = 2, newest_only: bool = True) -> None:
        with self._lock:
            self.buffer_count_calls.append(int(buffer_count))
            self.newest_only_calls.append(bool(newest_only))

    def set_trigger_mode(self, mode: str = "continuous") -> None:
        m = str(mode).lower()
        if m == "continuous":
            self.set_feature("AcquisitionMode", 2)
            self.set_feature("TriggerMode", 0)
        elif m in ("software", "software_trigger"):
            self.set_feature("AcquisitionMode", 2)
            self.set_feature("TriggerMode", 1)
            self.set_feature("TriggerSource", 0)
        else:
            raise ValueError(f"Unsupported trigger_mode: {mode!r}")

    def trigger_software(self) -> None:
        with self._lock:
            if not self.streaming:
                raise RuntimeError("Cannot trigger software while stream is off")
            self.software_trigger_count += 1
            self._pending_software_triggers += 1

    def _synthesize_frame(self, frame_idx: int) -> np.ndarray:
        h, w = self.shape
        px_name = str(self._features["PixelFormat"][1] if isinstance(self._features["PixelFormat"], tuple) else self._features["PixelFormat"]).upper()
        exp_ms = float(self._features.get("ExposureTime", 20000.0)) / 1000.0
        bl = float(self._features.get("BlackLevel", 80.0))
        yy, xx = np.mgrid[0:h, 0:w]
        pattern = 0.5 + 0.5 * np.cos(2.0 * math.pi * xx / 13.0) * np.cos(2.0 * math.pi * yy / 13.0)
        if "MONO12" in px_name:
            scale = min(3800.0, 120.0 * exp_ms)
            arr = np.clip(bl + scale * (0.6 + 0.35 * pattern) + (frame_idx % 5), 0, 4095).astype(np.uint16)
        else:
            scale = min(230.0, 8.0 * exp_ms)
            arr = np.clip(min(bl, 20.0) + scale * (0.6 + 0.35 * pattern) + (frame_idx % 5), 0, 255).astype(np.uint8)
        if self.reusable_buffer:
            if self._reusable_arr is None or self._reusable_arr.shape != arr.shape or self._reusable_arr.dtype != arr.dtype:
                self._reusable_arr = np.empty_like(arr)
            np.copyto(self._reusable_arr, arr)
            return self._reusable_arr
        return arr

    def get_image(self, timeout_ms: int = 2000) -> FrameResult:
        if self.frame_delay_s > 0.0:
            time.sleep(self.frame_delay_s)
        with self._lock:
            if not self.opened or not self.streaming:
                raise RuntimeError("Mock camera is not streaming")

            trig_val = scalar_value(self._features.get("TriggerMode", 0))
            if trig_val == 1:
                if self._pending_software_triggers <= 0:
                    return FrameResult(
                        data=None,
                        status=None,
                        frame_id=None,
                        device_ticks=None,
                        host_monotonic_ns=time.monotonic_ns(),
                        host_wall_s=time.time(),
                        is_timeout=True,
                        is_incomplete=False,
                    )
                self._pending_software_triggers -= 1

            plan_item = None
            if self._plan_idx < len(self.frame_plan):
                plan_item = self.frame_plan[self._plan_idx]
                self._plan_idx += 1

            if isinstance(plan_item, str):
                if plan_item == "disconnect":
                    raise RuntimeError("Mock camera disconnected")
                if plan_item == "timeout":
                    return FrameResult(
                        data=None,
                        status=None,
                        frame_id=None,
                        device_ticks=None,
                        host_monotonic_ns=time.monotonic_ns(),
                        host_wall_s=time.time(),
                        is_timeout=True,
                        is_incomplete=False,
                    )

            self._frame_counter += 1
            fid = self._frame_counter
            if isinstance(plan_item, dict):
                fid = int(plan_item.get("frame_id", fid))
                if plan_item.get("status", 0) != 0:
                    return FrameResult(
                        data=None,
                        status=int(plan_item["status"]),
                        frame_id=fid,
                        device_ticks=int(plan_item.get("ticks", fid * 1_000_000)),
                        host_monotonic_ns=time.monotonic_ns(),
                        host_wall_s=time.time(),
                        is_timeout=False,
                        is_incomplete=True,
                    )
                arr = np.asarray(plan_item["data"])
            elif isinstance(plan_item, str) and plan_item == "incomplete":
                return FrameResult(
                    data=None,
                    status=-1,
                    frame_id=fid,
                    device_ticks=fid * 1_000_000,
                    host_monotonic_ns=time.monotonic_ns(),
                    host_wall_s=time.time(),
                    is_timeout=False,
                    is_incomplete=True,
                )
            elif isinstance(plan_item, np.ndarray):
                if self.reusable_buffer:
                    if (
                        self._reusable_arr is None
                        or self._reusable_arr.shape != plan_item.shape
                        or self._reusable_arr.dtype != plan_item.dtype
                    ):
                        self._reusable_arr = np.empty_like(plan_item)
                    np.copyto(self._reusable_arr, plan_item)
                    arr = self._reusable_arr
                else:
                    arr = plan_item
            else:
                arr = self._synthesize_frame(fid)

            return FrameResult(
                data=arr,
                status=0,
                frame_id=fid,
                device_ticks=fid * 1_000_000,
                host_monotonic_ns=time.monotonic_ns(),
                host_wall_s=time.time(),
                is_timeout=False,
                is_incomplete=False,
            )

    def flush_queue(self) -> None:
        with self._lock:
            self.flush_count += 1

    def is_implemented(self, name: str) -> bool:
        return name in self._features

    def get_feature(self, name: str) -> Any:
        with self._lock:
            if name not in self._features:
                raise RuntimeError(f"Mock feature {name!r} not implemented")
            if name == "DeviceTemperature":
                sel = scalar_value(self._features["DeviceTemperatureSelector"])
                return float(self._temps_by_selector.get(sel, 25.0))
            return self._features[name]

    def set_feature(self, name: str, value: Any) -> None:
        with self._lock:
            if name not in self._features:
                raise RuntimeError(f"Mock feature {name!r} not implemented")
            if name == "FanEnable":
                self.fan_write_count += 1
            if name == "DeviceTemperatureSelector":
                self.temp_selector_writes += 1
            if name in self._enum_map:
                key = value.upper() if isinstance(value, str) else scalar_value(value)
                if key in self._enum_map[name]:
                    self._features[name] = self._enum_map[name][key]
                    return
                if isinstance(value, tuple):
                    self._features[name] = value
                    return
                self._features[name] = (key, str(key))
                return
            self._features[name] = value

    def get_feature_range(self, name: str) -> dict[str, Any] | None:
        return dict(self._ranges[name]) if name in self._ranges else None

    def read_temps(self) -> dict[str, Any]:
        with self._lock:
            orig_sel = self._features.get("DeviceTemperatureSelector")
            temps: dict[str, float] = {}
            try:
                for name, code in self._ranges["DeviceTemperatureSelector"].items():
                    self.set_feature("DeviceTemperatureSelector", code)
                    temps[name] = round(float(self.get_feature("DeviceTemperature")), 3)
            finally:
                if orig_sel is not None:
                    self._features["DeviceTemperatureSelector"] = orig_sel
            return {
                "sensor_temp_c": temps.get("Sensor"),
                "mainboard_temp_c": temps.get("Mainboard"),
                "temperatures": temps,
                "tec_enable": bool(self._tec_enable) if self.tec_implemented else None,
                "tec_target_c": round(float(self._features.get("TecTargetTemperature", 0.0)), 2),
                "fan_enable": bool(self._features.get("FanEnable", True)),
            }

    def set_tec(self, enable: bool, target_c: float = 0.0) -> tuple[bool, str]:
        with self._lock:
            if not self.tec_implemented:
                return False, "TEC not implemented on this camera"
            self.tec_write_count += 1
            if self.fail_tec_verify:
                return False, "TEC verification mismatch (injected)"
            self._tec_enable = bool(enable)
            self._features["TecTargetTemperature"] = float(target_c)
            return True, ""


def _backend_is_implemented(cam: Any, name: str) -> bool:
    if isinstance(cam, CameraBackend):
        return cam.is_implemented(name)
    feat = getattr(cam, name, None)
    return bool(feat is not None and feat.is_implemented())


def _backend_get(cam: Any, name: str) -> Any:
    if isinstance(cam, CameraBackend):
        return cam.get_feature(name)
    return getattr(cam, name).get()


def _coerce_feature_value(name: str, value: Any, *, feat: Any = None, gx_mod: Any = None) -> Any:
    """Resolve enum names to integer SDK enum codes when targeting raw gxipy features."""
    val = scalar_value(value)
    if not isinstance(val, str):
        return val
    upper = val.strip().upper()
    if name == "PixelFormat":
        if gx_mod is not None and hasattr(gx_mod, "GxPixelFormatEntry"):
            entry = getattr(gx_mod.GxPixelFormatEntry, upper, None)
            if entry is not None:
                return int(entry)
        if upper in _PIXEL_FORMAT_NAME_TO_INT:
            return _PIXEL_FORMAT_NAME_TO_INT[upper]
    if feat is not None and hasattr(feat, "get_range"):
        try:
            rng = feat.get_range()
            if isinstance(rng, dict):
                for k, v in rng.items():
                    if str(k).strip().upper() == upper and isinstance(v, int):
                        return int(v)
        except Exception:
            pass
    if upper == "OFF":
        return GX_AUTO_OFF
    if upper == "ON":
        return GX_SWITCH_ON
    return val


def _backend_set(cam: Any, name: str, value: Any) -> None:
    if isinstance(cam, CameraBackend):
        cam.set_feature(name, value)
        return
    feat = getattr(cam, name)
    gx_mod = sys.modules.get("gxipy")
    feat.set(_coerce_feature_value(name, value, feat=feat, gx_mod=gx_mod))


def snapshot_settings(cam: Any, names: Sequence[str]) -> dict[str, Any]:
    """Read and preserve pre-mutation camera settings (including enum tuples)."""
    snap: dict[str, Any] = {}
    for name in names:
        if _backend_is_implemented(cam, name):
            snap[name] = _backend_get(cam, name)
    return snap


def restore_settings(
    cam: Any,
    orig: dict[str, Any],
    names: Sequence[str] | None = None,
    *,
    verify: bool = True,
) -> dict[str, Any]:
    """Restore saved settings in reverse order and read back for verification."""
    order = list(names) if names is not None else list(reversed(list(orig.keys())))
    for name in order:
        if name not in orig or not _backend_is_implemented(cam, name):
            continue
        _backend_set(cam, name, scalar_value(orig[name]))

    readback: dict[str, Any] = {}
    for name in orig:
        if _backend_is_implemented(cam, name):
            readback[name] = _backend_get(cam, name)
    if verify:
        for name, expected in orig.items():
            if name not in readback:
                continue
            got = readback[name]
            if isinstance(expected, float) or isinstance(got, float):
                if not math.isclose(float(scalar_value(got)), float(scalar_value(expected)), abs_tol=1.0 if "Time" in name else 0.01):
                    raise RuntimeError(f"Setting {name!r} failed to restore: got {got!r}, expected {expected!r}")
            elif got != expected and scalar_value(got) != scalar_value(expected):
                raise RuntimeError(f"Setting {name!r} failed to restore: got {got!r}, expected {expected!r}")
    return readback


def _is_mono12_readback(val: Any, expected_int: int = GX_PIXEL_FORMAT_MONO12) -> bool:
    if isinstance(val, (tuple, list)):
        if not val:
            return False
        code = val[0]
        label = str(val[1]).strip().upper() if len(val) > 1 else ""
        if isinstance(code, int) and code != expected_int:
            return False
        if label and label != "MONO12":
            return False
        return (isinstance(code, int) and code == expected_int) or label == "MONO12"
    if isinstance(val, int):
        return val == expected_int
    return str(val).strip().upper() == "MONO12"


def configure_mars_mono12(
    cam: Any,
    *,
    exp_ms: float | None = 20.0,
    black_level: float = 80.0,
    gain_db: float = 0.0,
    reverse_xy: bool = False,
    newest_only: bool = True,
    buffer_count: int = 2,
    auto_expose: bool = False,
    disable_frame_rate_limit: bool = False,
) -> dict[str, Any]:
    """Explicitly configure a MARS-6500 camera for Mono12 capture."""
    gx_mod = sys.modules.get("gxipy")
    mono12_enum = (
        int(gx_mod.GxPixelFormatEntry.MONO12)
        if gx_mod is not None and hasattr(gx_mod, "GxPixelFormatEntry") and hasattr(gx_mod.GxPixelFormatEntry, "MONO12")
        else GX_PIXEL_FORMAT_MONO12
    )
    auto_off = (
        int(gx_mod.GxAutoEntry.OFF)
        if gx_mod is not None and hasattr(gx_mod, "GxAutoEntry") and hasattr(gx_mod.GxAutoEntry, "OFF")
        else GX_AUTO_OFF
    )
    switch_off = (
        int(gx_mod.GxSwitchEntry.OFF)
        if gx_mod is not None and hasattr(gx_mod, "GxSwitchEntry") and hasattr(gx_mod.GxSwitchEntry, "OFF")
        else GX_SWITCH_OFF
    )
    newest_enum = (
        int(gx_mod.GxDSStreamBufferHandlingModeEntry.NEWEST_ONLY)
        if gx_mod is not None
        and hasattr(gx_mod, "GxDSStreamBufferHandlingModeEntry")
        and hasattr(gx_mod.GxDSStreamBufferHandlingModeEntry, "NEWEST_ONLY")
        else GX_DS_BUFFER_NEWEST_ONLY
    )

    if not _backend_is_implemented(cam, "PixelFormat"):
        raise RuntimeError("Camera does not implement required PixelFormat for Mono12 profile")
    _backend_set(cam, "PixelFormat", mono12_enum)
    if _backend_is_implemented(cam, "BlackLevelAuto"):
        _backend_set(cam, "BlackLevelAuto", auto_off)
    if _backend_is_implemented(cam, "BlackLevel"):
        _backend_set(cam, "BlackLevel", float(black_level))
    if _backend_is_implemented(cam, "GainAuto"):
        _backend_set(cam, "GainAuto", auto_off)
    if _backend_is_implemented(cam, "Gain"):
        _backend_set(cam, "Gain", float(gain_db))
    if _backend_is_implemented(cam, "ExposureAuto"):
        _backend_set(cam, "ExposureAuto", auto_off)
    if _backend_is_implemented(cam, "TriggerMode"):
        _backend_set(cam, "TriggerMode", switch_off)
    if disable_frame_rate_limit and _backend_is_implemented(cam, "AcquisitionFrameRateMode"):
        try:
            _backend_set(cam, "AcquisitionFrameRateMode", switch_off)
        except Exception:
            pass
    if _backend_is_implemented(cam, "ReverseX"):
        _backend_set(cam, "ReverseX", bool(reverse_xy))
    if _backend_is_implemented(cam, "ReverseY"):
        _backend_set(cam, "ReverseY", bool(reverse_xy))

    if isinstance(cam, CameraBackend):
        cam.configure_stream_buffers(buffer_count=buffer_count, newest_only=newest_only)
    elif hasattr(cam, "data_stream") and cam.data_stream:
        ds = cam.data_stream[0]
        if hasattr(ds, "set_acquisition_buffer_number"):
            ds.set_acquisition_buffer_number(int(buffer_count))
        if newest_only and hasattr(ds, "StreamBufferHandlingMode"):
            sbhm = ds.StreamBufferHandlingMode
            if not hasattr(sbhm, "is_implemented") or sbhm.is_implemented():
                sbhm.set(newest_enum)

    init_exp_ms = float(exp_ms) if exp_ms is not None else 30.0
    if _backend_is_implemented(cam, "ExposureTime"):
        _backend_set(cam, "ExposureTime", float(init_exp_ms * 1000.0))

    if auto_expose and exp_ms is None and isinstance(cam, CameraBackend):
        for _ in range(5):
            cam.stream_on()
            try:
                res = cam.get_image(timeout_ms=3000)
                if res.is_timeout or res.is_incomplete or res.data is None:
                    raise RuntimeError("Auto-exposure frame acquisition failed")
                arr = res.data.copy()
            finally:
                cam.stream_off()
            p99 = float(np.percentile(arr[::8, ::8], 99))
            if 1400.0 <= p99 <= 3100.0:
                break
            cur_us = float(cam.get_feature("ExposureTime"))
            ratio = max(0.25, min(4.0, 2200.0 / max(p99 - float(black_level), 50.0)))
            new_us = max(2000.0, min(250000.0, cur_us * ratio))
            cam.set_feature("ExposureTime", new_us)
        cur_ms = float(cam.get_feature("ExposureTime")) / 1000.0
        if cur_ms >= 10.0:
            snapped_ms = max(10.0, round(cur_ms / 10.0) * 10.0)
            cam.set_feature("ExposureTime", float(snapped_ms * 1000.0))

    if not _backend_is_implemented(cam, "PixelFormat"):
        raise RuntimeError("Camera does not implement required PixelFormat for Mono12 profile")
    if not isinstance(cam, CameraBackend):
        px_feat = getattr(cam, "PixelFormat", None)
        if px_feat is not None and hasattr(px_feat, "is_readable") and not px_feat.is_readable():
            raise RuntimeError("PixelFormat feature is not readable for Mono12 verification")
    try:
        px_readback = _backend_get(cam, "PixelFormat")
    except Exception as exc:
        raise RuntimeError(f"PixelFormat readback failed: {exc}") from exc
    if not _is_mono12_readback(px_readback, mono12_enum):
        raise RuntimeError(f"PixelFormat verification failed: expected Mono12 ({hex(mono12_enum)}), got {px_readback!r}")

    actual_exp_ms = (
        round(float(_backend_get(cam, "ExposureTime")) / 1000.0, 3)
        if _backend_is_implemented(cam, "ExposureTime")
        else init_exp_ms
    )
    return {
        "model": str(_backend_get(cam, "DeviceModelName")) if _backend_is_implemented(cam, "DeviceModelName") else "",
        "sn": str(_backend_get(cam, "DeviceSerialNumber")) if _backend_is_implemented(cam, "DeviceSerialNumber") else "",
        "width": int(_backend_get(cam, "Width")) if _backend_is_implemented(cam, "Width") else 0,
        "height": int(_backend_get(cam, "Height")) if _backend_is_implemented(cam, "Height") else 0,
        "pixel_format": "Mono12",
        "exp_ms": actual_exp_ms,
        "black_level": float(black_level),
        "gain_db": float(gain_db),
        "reverse_xy": bool(reverse_xy),
    }


@dataclasses.dataclass
class BurstRequest:
    req_id: int
    target_n: int
    deadline_mono: float
    min_interval_s: float = 0.0
    last_accept_mono: float = -1e9
    frames: list[np.ndarray] = dataclasses.field(default_factory=list)
    ts_list: list[float] = dataclasses.field(default_factory=list)
    mono_ns_list: list[int] = dataclasses.field(default_factory=list)
    frame_ids: list[int | None] = dataclasses.field(default_factory=list)
    device_ticks: list[int | None] = dataclasses.field(default_factory=list)
    seqs: list[int] = dataclasses.field(default_factory=list)
    exp_ms_list: list[float] = dataclasses.field(default_factory=list)
    frame_gap_detected: bool = False
    cancelled: bool = False
    cancel_reason: str = ""
    done_event: threading.Event = dataclasses.field(default_factory=threading.Event)
    on_frame: Callable[[int, np.ndarray, float], None] | None = None
    stream_queue: queue.Queue[Any] | None = None
    kept_count: int = 0
    skipped_count: int = 0
    stream_state: str = ""


class CameraStreamWorker:
    """Single-owner-thread streaming camera worker with safe burst capture and multi-preview support."""

    def __init__(
        self,
        *,
        backend_factory: Callable[[], CameraBackend] | None = None,
        mock: bool = False,
        serial: str | None = None,
        index: int | None = None,
        model_contains: str | None = "MARS",
        allow_index_fallback: bool = True,
        force_ip: str | None = None,
        netmask: str = "255.255.255.0",
        gateway: str = "0.0.0.0",
        exp_ms: float = 20.0,
        black_level: float = 80.0,
        gain_db: float = 0.0,
        reverse_xy: bool = False,
        newest_only: bool = True,
        buffer_count: int = 2,
        disable_frame_rate_limit: bool = False,
        flush_after_exp_change: int = 0,
        configure_fn: Callable[[CameraBackend, CameraStreamWorker], dict[str, Any]] | None = None,
        preview_builder: Callable[[np.ndarray, CameraStreamWorker], Any] | None = None,
        placeholders: dict[str, bytes] | None = None,
        poll_temps: bool = True,
        temp_poll_interval_s: float = 2.0,
        reconnect: bool = True,
        auto_start: bool = True,
        async_preview: bool = False,
        preview_min_interval_s: float = 0.0,
        burst_preview_interval_s: float = 0.25,
    ):
        self.lock = threading.Lock()
        self.cond = threading.Condition()
        self.stop_event = threading.Event()
        self.cap_req_lock = threading.Lock()

        self.mock = bool(mock)
        self.serial = serial
        self.index = index
        self.model_contains = model_contains
        self.allow_index_fallback = bool(allow_index_fallback)
        self.force_ip = force_ip
        self.netmask = str(netmask)
        self.gateway = str(gateway)
        self._configure_fn = configure_fn
        self._preview_builder = preview_builder
        self.poll_temps = bool(poll_temps)
        self.temp_poll_interval_s = float(temp_poll_interval_s)
        self.reconnect = bool(reconnect)
        self.newest_only = bool(newest_only)
        self.buffer_count = int(buffer_count)
        self.disable_frame_rate_limit = bool(disable_frame_rate_limit)
        self.flush_after_exp_change = max(0, int(flush_after_exp_change))
        self.async_preview = bool(async_preview)
        self.preview_min_interval_s = max(0.0, float(preview_min_interval_s))
        self.burst_preview_interval_s = max(0.0, float(burst_preview_interval_s))
        self._preview_slot_lock = threading.Lock()
        self._preview_event = threading.Event()
        self._pending_preview_arr: np.ndarray | None = None
        self._preview_busy = False
        self._last_preview_submit = -1e9
        self._last_preview_error = ""
        self._preview_thread: threading.Thread | None = None

        if backend_factory is not None:
            self._backend_factory = backend_factory
        elif self.mock:
            self._backend_factory = lambda: MockCameraBackend()
        else:
            self._backend_factory = lambda: DahengCameraBackend()

        self.exp_ms = float(exp_ms)
        self.black_level = float(black_level)
        self.gain_db = float(gain_db)
        self.reverse_xy = bool(reverse_xy)
        self.pending_exp_ms: float | None = None
        self.pending_tec_cmd: tuple[bool, float] | None = None

        self._active_req: BurstRequest | None = None
        self._req_counter = 0

        self.connected = False
        self.connected_at_mono: float | None = None
        self.serial_number = ""
        self.model_name = ""
        self.width = 0
        self.height = 0
        self.pixel_format = ""
        self.last_error = ""
        self.fps = 0.0
        self.raw_frame_seq = 0
        self.last_frame_unix = 0.0
        self.last_device_frame_id: int | None = None
        self.frame_gap_count = 0

        self.temp_info: dict[str, Any] = {
            "sensor_temp_c": None,
            "mainboard_temp_c": None,
            "temperatures": {},
            "tec_enable": None,
            "tec_target_c": None,
            "fan_enable": None,
        }
        self._last_temp_poll = 0.0
        self._temp_req_event = threading.Event()
        self._temp_done_event = threading.Event()

        self.previews: dict[str, bytes] = dict(placeholders or {})
        self.preview_seqs: dict[str, int] = {k: 0 for k in self.previews}
        self.latest_jpg: bytes = self.previews.get("main", self.previews.get("full", b""))
        self.frame_seq = 0
        self.preview_stats: dict[str, Any] = {}

        self.thread: threading.Thread | None = None
        if auto_start:
            self.start()

    def start(self) -> None:
        if self.thread is not None and self.thread.is_alive():
            return
        self.stop_event.clear()
        if self.async_preview and self._preview_builder is not None:
            self._preview_thread = threading.Thread(
                target=self._preview_loop, daemon=True, name="camera-preview-worker"
            )
            self._preview_thread.start()
        self.thread = threading.Thread(target=self._run, daemon=True, name="camera-stream-worker")
        self.thread.start()

    def _preview_loop(self) -> None:
        while not self.stop_event.is_set():
            self._preview_event.wait(timeout=0.5)
            if self.stop_event.is_set():
                break
            self._preview_event.clear()
            with self._preview_slot_lock:
                arr = self._pending_preview_arr
                self._pending_preview_arr = None
            if arr is None:
                continue
            try:
                self._publish_previews(arr)
            except Exception as exc:
                with self._preview_slot_lock:
                    self._last_preview_error = str(exc)
            finally:
                with self._preview_slot_lock:
                    self._preview_busy = False

    def _submit_preview_async(
        self,
        raw_arr: np.ndarray,
        reusable_copy: np.ndarray | None,
        burst_active: bool,
        now_pc: float,
    ) -> None:
        """Schedule asynchronous preview build; preview_builder must treat arr as read-only."""
        if self._preview_builder is None:
            return
        min_iv = self.burst_preview_interval_s if burst_active else self.preview_min_interval_s
        if (now_pc - self._last_preview_submit) < min_iv:
            return
        with self._preview_slot_lock:
            if self._preview_busy:
                return
        # Allocate copy outside _preview_busy=True so any MemoryError/copy failure cannot wedge preview permanently
        try:
            snap = reusable_copy if reusable_copy is not None else raw_arr.copy()
        except Exception as exc:
            with self._preview_slot_lock:
                self._last_preview_error = str(exc)
            return
        with self._preview_slot_lock:
            if self._preview_busy:
                return
            self._preview_busy = True
            self._pending_preview_arr = snap
            self._last_preview_submit = now_pc
        self._preview_event.set()

    def request_exposure(self, exp_ms: float) -> float:
        exp_val = max(0.1, min(1000.0, float(exp_ms)))
        with self.lock:
            self.pending_exp_ms = exp_val
        return exp_val

    def request_tec(self, enable: bool, target_c: float = 0.0) -> None:
        with self.lock:
            self.pending_tec_cmd = (bool(enable), float(target_c))

    def read_temps_fresh(self, timeout: float = 2.0) -> dict[str, Any]:
        if not self.connected:
            with self.lock:
                return dict(self.temp_info)
        self._temp_done_event.clear()
        self._temp_req_event.set()
        self._temp_done_event.wait(timeout=timeout)
        with self.lock:
            return {
                **self.temp_info,
                "temperatures": dict(self.temp_info.get("temperatures") or {}),
            }

    def get_preview(self, name: str = "main") -> tuple[int, bytes]:
        with self.cond:
            if name in self.previews:
                return self.preview_seqs.get(name, self.frame_seq), self.previews[name]
            return self.frame_seq, self.latest_jpg

    def cancel_active_capture(self, reason: str = "cancelled") -> None:
        with self.cap_req_lock:
            req = self._active_req
            if req is not None:
                req.cancelled = True
                req.cancel_reason = reason
                self._active_req = None
                if req.stream_queue is not None:
                    while True:
                        try:
                            req.stream_queue.put_nowait(None)
                            break
                        except queue.Full:
                            try:
                                req.stream_queue.get_nowait()
                            except queue.Empty:
                                break
                req.done_event.set()

    def _ingest_frame(
        self,
        frame: FrameResult,
        arr: np.ndarray,
        applied_exp_ms: float,
        *,
        copy_on_accept: bool = False,
    ) -> tuple[int, np.ndarray | None, bool]:
        ts = frame.host_wall_s
        now_mono = time.monotonic()
        with self.lock:
            self.raw_frame_seq += 1
            raw_seq = self.raw_frame_seq
            self.last_frame_unix = ts
            gap = False
            if (
                frame.frame_id is not None
                and self.last_device_frame_id is not None
                and frame.frame_id != self.last_device_frame_id + 1
            ):
                gap = True
                self.frame_gap_count += 1
            if frame.frame_id is not None:
                self.last_device_frame_id = frame.frame_id

        accepted_copy: np.ndarray | None = None
        cb: Callable[[int, np.ndarray, float], None] | None = None
        accepted_idx = -1
        burst_active = False
        done_req: BurstRequest | None = None
        with self.cap_req_lock:
            req = self._active_req
            if req is not None:
                burst_active = True
                if req.cancelled or now_mono > req.deadline_mono:
                    req.cancelled = True
                    if not req.cancel_reason:
                        req.cancel_reason = "deadline_exceeded"
                    self._active_req = None
                    if req.stream_queue is not None:
                        while True:
                            try:
                                req.stream_queue.put_nowait(None)
                                break
                            except queue.Full:
                                try:
                                    req.stream_queue.get_nowait()
                                except queue.Empty:
                                    break
                    req.done_event.set()
                    burst_active = False
                elif req.stream_queue is not None:
                    if req.min_interval_s <= 0.0 or (now_mono - req.last_accept_mono) >= req.min_interval_s:
                        req.last_accept_mono = now_mono
                        accepted_copy = arr.copy() if copy_on_accept else arr
                        item = (
                            accepted_copy,
                            ts,
                            frame.host_monotonic_ns,
                            frame.frame_id,
                            frame.device_ticks,
                            raw_seq,
                            float(applied_exp_ms),
                        )
                        try:
                            req.stream_queue.put_nowait(item)
                        except queue.Full:
                            try:
                                req.stream_queue.get_nowait()
                            except queue.Empty:
                                pass
                            try:
                                req.stream_queue.put_nowait(item)
                            except queue.Full:
                                pass
                elif req.min_interval_s <= 0.0 or (now_mono - req.last_accept_mono) >= req.min_interval_s:
                    req.last_accept_mono = now_mono
                    accepted_copy = arr.copy() if copy_on_accept else arr
                    accepted_idx = len(req.frames)
                    req.frames.append(accepted_copy)
                    req.ts_list.append(ts)
                    req.mono_ns_list.append(frame.host_monotonic_ns)
                    req.frame_ids.append(frame.frame_id)
                    req.device_ticks.append(frame.device_ticks)
                    req.seqs.append(raw_seq)
                    req.exp_ms_list.append(float(applied_exp_ms))
                    req.kept_count = len(req.frames)
                    cb = req.on_frame
                    if gap and len(req.frames) > 1:
                        req.frame_gap_detected = True
                    if len(req.frames) >= req.target_n:
                        self._active_req = None
                        done_req = req
                        burst_active = False
        if cb is not None and accepted_copy is not None:
            try:
                cb(accepted_idx, accepted_copy, ts)
            except Exception:
                pass
        if done_req is not None:
            done_req.done_event.set()
        return raw_seq, accepted_copy, burst_active

    def _publish_previews(self, arr: np.ndarray) -> None:
        if self._preview_builder is None:
            return
        res = self._preview_builder(arr, self)
        extra_stats: dict[str, Any] = {}
        named: dict[str, bytes] = {}
        if isinstance(res, dict):
            named = {str(k): bytes(v) for k, v in res.items() if v}
        elif isinstance(res, tuple) and len(res) == 2:
            img_part, stats_part = res
            if isinstance(img_part, dict):
                named = {str(k): bytes(v) for k, v in img_part.items() if v}
            elif img_part:
                named = {"main": bytes(img_part)}
            if isinstance(stats_part, dict):
                extra_stats = stats_part
        elif isinstance(res, (bytes, bytearray)) and res:
            named = {"main": bytes(res)}

        if extra_stats:
            with self.lock:
                self.preview_stats.update(extra_stats)

        if named:
            with self.cond:
                for k, jpg in named.items():
                    self.previews[k] = jpg
                    self.preview_seqs[k] = self.preview_seqs.get(k, 0) + 1
                self.latest_jpg = named.get("main", named.get("full", next(iter(named.values()))))
                self.frame_seq += 1
                self.cond.notify_all()

    def _run(self) -> None:
        while not self.stop_event.is_set():
            backend: CameraBackend | None = None
            try:
                backend = self._backend_factory()
                open_kwargs: dict[str, Any] = {
                    "serial": self.serial,
                    "index": self.index,
                    "model_contains": self.model_contains,
                    "allow_index_fallback": self.allow_index_fallback,
                }
                if self.force_ip is not None:
                    open_kwargs["force_ip"] = self.force_ip
                    open_kwargs["netmask"] = self.netmask
                    open_kwargs["gateway"] = self.gateway
                info = backend.open(**open_kwargs)
                if self._configure_fn is not None:
                    meta = self._configure_fn(backend, self) or {}
                else:
                    meta = configure_mars_mono12(
                        backend,
                        exp_ms=self.exp_ms,
                        black_level=self.black_level,
                        gain_db=self.gain_db,
                        reverse_xy=self.reverse_xy,
                        newest_only=self.newest_only,
                        buffer_count=self.buffer_count,
                        disable_frame_rate_limit=self.disable_frame_rate_limit,
                    )
                temps0 = backend.read_temps() if self.poll_temps else dict(self.temp_info)
                backend.stream_on()

                with self.lock:
                    self.connected = True
                    self.connected_at_mono = time.monotonic()
                    self.serial_number = str(meta.get("sn", info.get("sn", "")))
                    self.model_name = str(meta.get("model", info.get("model_name", "")))
                    self.width = int(meta.get("width", info.get("width", 0)))
                    self.height = int(meta.get("height", info.get("height", 0)))
                    self.pixel_format = str(meta.get("pixel_format", ""))
                    if "exp_ms" in meta:
                        self.exp_ms = float(meta["exp_ms"])
                    self.temp_info = temps0
                    self._last_temp_poll = time.monotonic()
                    self.last_device_frame_id = None
                    self.last_error = ""

                t_last = time.perf_counter()
                ema_fps = 0.0
                consecutive_misses = 0

                while not self.stop_event.is_set():
                    with self.lock:
                        p_exp = self.pending_exp_ms
                        p_tec = self.pending_tec_cmd

                    if p_exp is not None:
                        try:
                            backend.stream_off()
                            target_us = float(p_exp) * 1000.0
                            erng = backend.get_feature_range("ExposureTime")
                            if isinstance(erng, dict):
                                lo = float(erng.get("min", 100.0))
                                hi = float(erng.get("max", 1_000_000.0))
                                target_us = max(lo, min(hi, target_us))
                            backend.set_feature("ExposureTime", target_us)
                            actual_exp = round(float(backend.get_feature("ExposureTime")) / 1000.0, 3)
                            with self.lock:
                                self.exp_ms = actual_exp
                                self.last_error = ""
                        except Exception as exc:
                            with self.lock:
                                self.last_error = f"Exposure set failed: {exc}"
                        finally:
                            with self.lock:
                                if self.pending_exp_ms == p_exp:
                                    self.pending_exp_ms = None
                            backend.stream_on()
                        for _ in range(self.flush_after_exp_change):
                            if self.stop_event.is_set():
                                break
                            backend.get_image(timeout_ms=2000)

                    if p_tec is not None:
                        ok_tec, err_tec = backend.set_tec(p_tec[0], p_tec[1])
                        temps_after = backend.read_temps()
                        with self.lock:
                            self.temp_info = temps_after
                            if self.pending_tec_cmd == p_tec:
                                self.pending_tec_cmd = None
                            if not ok_tec:
                                self.last_error = f"TEC set failed: {err_tec}"

                    now_m = time.monotonic()
                    with self.cap_req_lock:
                        has_active_burst = self._active_req is not None
                    if self._temp_req_event.is_set() or (
                        self.poll_temps
                        and (not has_active_burst)
                        and (now_m - self._last_temp_poll) >= self.temp_poll_interval_s
                    ):
                        temps = backend.read_temps()
                        with self.lock:
                            self.temp_info = temps
                            self._last_temp_poll = now_m
                        if self._temp_req_event.is_set():
                            self._temp_req_event.clear()
                            self._temp_done_event.set()

                    with self.lock:
                        cur_exp = float(self.exp_ms)

                    frame = backend.get_image(timeout_ms=2000)
                    if frame.is_timeout or frame.is_incomplete or frame.data is None:
                        consecutive_misses += 1
                        if consecutive_misses >= 5:
                            raise RuntimeError("Camera stream timed out (5 consecutive missed frames)")
                        continue
                    consecutive_misses = 0

                    now_pc = time.perf_counter()
                    if self.async_preview:
                        _, accepted_copy, burst_active = self._ingest_frame(
                            frame, frame.data, cur_exp, copy_on_accept=True
                        )
                        self._submit_preview_async(frame.data, accepted_copy, burst_active, now_pc)
                    else:
                        copied = frame.data.copy()
                        self._ingest_frame(frame, copied, cur_exp, copy_on_accept=False)
                        self._publish_previews(copied)

                    inst_fps = 1.0 / max(now_pc - t_last, 1e-4)
                    t_last = now_pc
                    ema_fps = inst_fps if ema_fps == 0.0 else (0.8 * ema_fps + 0.2 * inst_fps)
                    with self.lock:
                        self.fps = round(ema_fps, 1)

                backend.stream_off()
            except Exception as exc:
                self.cancel_active_capture(reason=f"stream_error: {exc}")
                with self.lock:
                    self.connected = False
                    self.fps = 0.0
                    self.last_error = str(exc)
                self._temp_done_event.set()
                with self.cond:
                    self.frame_seq += 1
                    self.cond.notify_all()
                if not self.reconnect or self.stop_event.is_set():
                    break
                self.stop_event.wait(0.2 if self.mock else 1.0)
            finally:
                if backend is not None:
                    try:
                        backend.close()
                    except Exception:
                        pass
                with self.lock:
                    self.connected = False

        self.cancel_active_capture(reason="shutdown")
        self._temp_done_event.set()
        with self.cond:
            self.cond.notify_all()

    def grab_raw_burst(
        self,
        n_frames: int = 1,
        timeout: float | None = None,
        *,
        require_contiguous_ids: bool = False,
        min_interval_s: float = 0.0,
        on_frame: Callable[[int, np.ndarray, float], None] | None = None,
    ) -> dict[str, Any]:
        n_req = max(1, int(n_frames))
        interval = max(0.0, float(min_interval_s))
        total_timeout = (
            float(timeout)
            if timeout is not None
            else max(5.0, n_req * max(2.0, interval + 1.0) + 3.0)
        )
        deadline = time.monotonic() + total_timeout

        with self.cap_req_lock:
            if self._active_req is not None and not self._active_req.cancelled:
                return {
                    "ok": False,
                    "req_id": -1,
                    "requested": n_req,
                    "kept": 0,
                    "frames": [],
                    "ts_list": [],
                    "mono_ns_list": [],
                    "frame_ids": [],
                    "device_ticks": [],
                    "seqs": [],
                    "exp_ms_per_frame": [],
                    "frame_gap_detected": False,
                    "error": "Another burst capture is already active",
                }
            self._req_counter += 1
            req = BurstRequest(
                req_id=self._req_counter,
                target_n=n_req,
                deadline_mono=deadline,
                min_interval_s=interval,
                on_frame=on_frame,
            )
            self._active_req = req

        completed_cleanly = req.done_event.wait(timeout=total_timeout)

        with self.cap_req_lock:
            if self._active_req is req:
                req.cancelled = True
                req.cancel_reason = req.cancel_reason or "timeout"
                self._active_req = None
            frames = list(req.frames)
            ts_list = list(req.ts_list)
            mono_ns_list = list(req.mono_ns_list)
            frame_ids = list(req.frame_ids)
            device_ticks = list(req.device_ticks)
            seqs = list(req.seqs)
            exp_list = list(req.exp_ms_list)
            gap = bool(req.frame_gap_detected)
            cancel_reason = req.cancel_reason
            cancelled = bool(req.cancelled)

        # Require done_event completion (guarantees final on_frame callback has returned!) in addition to frame count
        if (not completed_cleanly) or cancelled or (len(frames) != n_req):
            err = f"Burst incomplete ({len(frames)}/{n_req})"
            if not completed_cleanly and len(frames) == n_req:
                err = f"Burst callback did not complete before timeout ({len(frames)}/{n_req})"
            if cancel_reason:
                err = f"{err}: {cancel_reason}"
            return {
                "ok": False,
                "req_id": req.req_id,
                "requested": n_req,
                "kept": len(frames),
                "frames": frames,
                "ts_list": ts_list,
                "mono_ns_list": mono_ns_list,
                "frame_ids": frame_ids,
                "device_ticks": device_ticks,
                "seqs": seqs,
                "exp_ms_per_frame": exp_list,
                "frame_gap_detected": gap,
                "error": err,
            }
        if len(set(exp_list)) > 1:
            return {
                "ok": False,
                "req_id": req.req_id,
                "requested": n_req,
                "kept": len(frames),
                "frames": frames,
                "ts_list": ts_list,
                "mono_ns_list": mono_ns_list,
                "frame_ids": frame_ids,
                "device_ticks": device_ticks,
                "seqs": seqs,
                "exp_ms_per_frame": exp_list,
                "frame_gap_detected": gap,
                "error": f"Exposure changed mid-burst: {exp_list}",
            }
        if require_contiguous_ids and gap:
            return {
                "ok": False,
                "req_id": req.req_id,
                "requested": n_req,
                "kept": len(frames),
                "frames": frames,
                "ts_list": ts_list,
                "mono_ns_list": mono_ns_list,
                "frame_ids": frame_ids,
                "device_ticks": device_ticks,
                "seqs": seqs,
                "exp_ms_per_frame": exp_list,
                "frame_gap_detected": gap,
                "error": f"Device frame ID gap detected inside burst: {frame_ids}",
            }
        return {
            "ok": True,
            "req_id": req.req_id,
            "requested": n_req,
            "kept": len(frames),
            "frames": frames,
            "ts_list": ts_list,
            "mono_ns_list": mono_ns_list,
            "frame_ids": frame_ids,
            "device_ticks": device_ticks,
            "seqs": seqs,
            "exp_ms_per_frame": exp_list,
            "frame_gap_detected": gap,
            "error": "",
        }

    def grab_filtered_burst(
        self,
        target_n: int,
        accept_fn: Callable[[np.ndarray, float], tuple[str, str]],
        timeout: float = 45.0,
        *,
        min_interval_s: float = 0.18,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Stream live raw frames and evaluate each via accept_fn(frame, ts) -> (action, state).

        action:
          - 'accept': keep frame toward target_n
          - 'reset_accept': discard prior kept frames (e.g. cleaner template discovered) and keep this one
          - 'skip': discard frame without aborting; continue streaming until target_n or timeout/cancel
        Never blocks the camera acquisition thread; uses a bounded 2-slot newest-only queue.
        """
        n_req = max(1, int(target_n))
        interval = max(0.0, float(min_interval_s))
        total_timeout = max(2.0, float(timeout))
        deadline = time.monotonic() + total_timeout
        sq: queue.Queue[Any] = queue.Queue(maxsize=2)

        with self.cap_req_lock:
            if self._active_req is not None and not self._active_req.cancelled:
                return {
                    "ok": False,
                    "req_id": -1,
                    "requested": n_req,
                    "kept": 0,
                    "skipped": 0,
                    "evaluated": 0,
                    "frames": [],
                    "ts_list": [],
                    "exp_ms_per_frame": [],
                    "cancelled": False,
                    "error": "Another burst capture is already active",
                }
            self._req_counter += 1
            req = BurstRequest(
                req_id=self._req_counter,
                target_n=n_req,
                deadline_mono=deadline,
                min_interval_s=interval,
                stream_queue=sq,
                stream_state="acquiring",
            )
            self._active_req = req

        kept_frames: list[np.ndarray] = []
        kept_ts: list[float] = []
        kept_mono: list[int] = []
        kept_fids: list[int | None] = []
        kept_ticks: list[int | None] = []
        kept_seqs: list[int] = []
        kept_exps: list[float] = []
        skipped_cnt = 0
        evaluated_cnt = 0
        reason_counts: dict[str, int] = {}
        local_cancel_reason = ""

        try:
            while len(kept_frames) < n_req:
                if cancel_event is not None and cancel_event.is_set():
                    local_cancel_reason = "user_cancelled"
                    break
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    local_cancel_reason = "timeout"
                    break
                try:
                    item = sq.get(timeout=min(0.15, rem))
                except queue.Empty:
                    with self.cap_req_lock:
                        if req.cancelled:
                            local_cancel_reason = req.cancel_reason or "cancelled"
                            break
                    continue
                if item is None:
                    with self.cap_req_lock:
                        local_cancel_reason = req.cancel_reason or "cancelled"
                    break

                fr_arr, ts_w, mono_ns, fid, dtick, rseq, exp_v = item
                evaluated_cnt += 1
                try:
                    action, state_lbl = accept_fn(fr_arr, ts_w)
                except Exception as exc:
                    action, state_lbl = "skip", f"eval_err:{exc}"

                # Re-check cancellation and deadline AFTER accept_fn finishes (prevents final-frame race!)
                if cancel_event is not None and cancel_event.is_set():
                    local_cancel_reason = "user_cancelled"
                    break
                with self.cap_req_lock:
                    if req.cancelled:
                        local_cancel_reason = req.cancel_reason or "cancelled"
                        break
                if time.monotonic() > deadline:
                    local_cancel_reason = "timeout"
                    break

                if action == "reset_accept":
                    skipped_cnt += len(kept_frames)
                    kept_frames = [fr_arr]
                    kept_ts = [ts_w]
                    kept_mono = [mono_ns]
                    kept_fids = [fid]
                    kept_ticks = [dtick]
                    kept_seqs = [rseq]
                    kept_exps = [exp_v]
                    reason_counts["bootstrap_upgraded"] = reason_counts.get("bootstrap_upgraded", 0) + 1
                elif action == "accept":
                    kept_frames.append(fr_arr)
                    kept_ts.append(ts_w)
                    kept_mono.append(mono_ns)
                    kept_fids.append(fid)
                    kept_ticks.append(dtick)
                    kept_seqs.append(rseq)
                    kept_exps.append(exp_v)
                else:
                    skipped_cnt += 1
                    key_r = str(state_lbl or "skipped")
                    reason_counts[key_r] = reason_counts.get(key_r, 0) + 1

                with self.cap_req_lock:
                    req.kept_count = len(kept_frames)
                    req.skipped_count = skipped_cnt
                    req.stream_state = str(state_lbl or ("collecting" if action != "skip" else "waiting_clear"))
        finally:
            if not local_cancel_reason:
                if cancel_event is not None and cancel_event.is_set():
                    local_cancel_reason = "user_cancelled"
                elif time.monotonic() > deadline:
                    local_cancel_reason = "timeout"
            with self.cap_req_lock:
                if self._active_req is req:
                    if local_cancel_reason or len(kept_frames) < n_req:
                        req.cancelled = True
                        req.cancel_reason = req.cancel_reason or local_cancel_reason or "timeout"
                    self._active_req = None
                req.done_event.set()
                cancelled_final = bool(req.cancelled) or bool(local_cancel_reason)
                cancel_reason_final = local_cancel_reason or req.cancel_reason

        if cancelled_final or len(kept_frames) != n_req:
            if cancel_reason_final in ("user_cancelled", "anchor_cancelled"):
                err = "已取消采集"
            elif cancel_reason_final in ("timeout", "deadline_exceeded"):
                err = f"等待清晰画面超时（已收 {len(kept_frames)}/{n_req} 帧，跳过 {skipped_cnt} 帧）"
            else:
                err = f"流式采集未完成 ({len(kept_frames)}/{n_req}): {cancel_reason_final}"
            return {
                "ok": False,
                "req_id": req.req_id,
                "requested": n_req,
                "kept": len(kept_frames),
                "skipped": skipped_cnt,
                "evaluated": evaluated_cnt,
                "reason_counts": reason_counts,
                "frames": kept_frames,
                "ts_list": kept_ts,
                "exp_ms_per_frame": kept_exps,
                "cancelled": cancel_reason_final in ("user_cancelled", "anchor_cancelled"),
                "cancel_reason": cancel_reason_final,
                "error": err,
            }
        if len(set(kept_exps)) > 1:
            return {
                "ok": False,
                "req_id": req.req_id,
                "requested": n_req,
                "kept": len(kept_frames),
                "skipped": skipped_cnt,
                "evaluated": evaluated_cnt,
                "reason_counts": reason_counts,
                "frames": kept_frames,
                "ts_list": kept_ts,
                "exp_ms_per_frame": kept_exps,
                "cancelled": False,
                "cancel_reason": "exposure_changed",
                "error": f"Exposure changed mid-burst: {kept_exps}",
            }
        return {
            "ok": True,
            "req_id": req.req_id,
            "requested": n_req,
            "kept": len(kept_frames),
            "skipped": skipped_cnt,
            "evaluated": evaluated_cnt,
            "reason_counts": reason_counts,
            "frames": kept_frames,
            "ts_list": kept_ts,
            "mono_ns_list": kept_mono,
            "frame_ids": kept_fids,
            "device_ticks": kept_ticks,
            "seqs": kept_seqs,
            "exp_ms_per_frame": kept_exps,
            "frame_gap_detected": False,
            "cancelled": False,
            "cancel_reason": "",
            "error": "",
        }

    def wait_fresh_frames(
        self,
        n_discard: int = 2,
        min_delay_s: float = 0.25,
        timeout_s: float = 4.0,
        *,
        raise_on_error: bool = True,
    ) -> bool:
        """Barrier after motor motion: wait for fresh frames or fail explicitly on disconnect/timeout."""
        if min_delay_s > 0.0:
            if self.stop_event.wait(min_delay_s):
                if raise_on_error:
                    raise RuntimeError("Worker stopped while waiting for fresh frames")
                return False
        with self.lock:
            if not self.connected:
                if raise_on_error:
                    raise RuntimeError(self.last_error or "Camera disconnected before fresh-frame barrier")
                return False
            target_seq = self.raw_frame_seq + max(1, int(n_discard))

        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            if self.stop_event.is_set():
                if raise_on_error:
                    raise RuntimeError("Worker stopped during fresh-frame barrier")
                return False
            with self.lock:
                if not self.connected:
                    if raise_on_error:
                        raise RuntimeError(self.last_error or "Camera disconnected during fresh-frame barrier")
                    return False
                if self.raw_frame_seq >= target_seq:
                    return True
            time.sleep(0.02)

        if raise_on_error:
            raise TimeoutError(f"Timed out waiting {timeout_s}s for {n_discard} fresh frames")
        return False

    def status(self) -> dict[str, Any]:
        with self.lock:
            conn_age = (
                round(time.monotonic() - self.connected_at_mono, 1)
                if self.connected and self.connected_at_mono is not None
                else None
            )
            frame_age = (
                round(max(0.0, time.time() - self.last_frame_unix), 2)
                if self.last_frame_unix > 0.0
                else None
            )
            return {
                "connected": self.connected,
                "connected_age_s": conn_age,
                "serial_number": self.serial_number,
                "model_name": self.model_name,
                "width": self.width,
                "height": self.height,
                "pixel_format": self.pixel_format,
                "exp_ms": self.exp_ms,
                "pending_exp_ms": self.pending_exp_ms,
                "exp_pending": self.pending_exp_ms is not None,
                "black_level": self.black_level,
                "gain_db": self.gain_db,
                "fps": self.fps,
                "raw_frame_seq": self.raw_frame_seq,
                "frame_age_s": frame_age,
                "frame_gap_count": self.frame_gap_count,
                "temps": dict(self.temp_info),
                "error": self.last_error,
            }

    def shutdown(self) -> None:
        self.stop_event.set()
        self.cancel_active_capture(reason="shutdown")
        self._temp_done_event.set()
        self._preview_event.set()
        with self.cond:
            self.cond.notify_all()
        if self.thread is not None:
            self.thread.join(timeout=4.0)
        if self._preview_thread is not None:
            self._preview_thread.join(timeout=2.0)
