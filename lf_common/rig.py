"""Safe dual-ZWO EAFN motor controller, DLL/mock backends, and config loader."""

from __future__ import annotations

import ctypes
import importlib.resources
import json
import os
import pathlib
import threading
import time
from typing import Any, Callable, Protocol, runtime_checkable

SDK_DIR = r"C:\Users\Thinkpad\zwo_eaf_sdk"
CFG_PATH = os.path.join(SDK_DIR, "rig_devices.json")
DLL_PATH = os.path.join(SDK_DIR, "EAF_focuser.dll")


class EAF_ID(ctypes.Structure):
    _fields_ = [("id", ctypes.c_ubyte * 8)]


class EAF_ERROR_MSG(ctypes.Structure):
    _fields_ = [("motor_error_code", ctypes.c_char * 3), ("battery_error_code", ctypes.c_char * 3)]


@runtime_checkable
class EAFBackend(Protocol):
    def open_by_sn(self, sn_map: dict[str, str]) -> dict[str, int]: ...
    def get_pos(self, role: str) -> int: ...
    def reset_pos(self, role: str, value: int) -> int: ...
    def get_temp(self, role: str) -> float: ...
    def move_raw(self, role: str, target: int, timeout_s: float = 20.0) -> tuple[int, str]: ...
    def close(self) -> None: ...


class ZwoEafDllBackend:
    """Real ctypes backend around ``EAF_focuser.dll`` with leak-free open/close."""

    def __init__(self, dll_path: str | os.PathLike[str] = DLL_PATH):
        self.dll_path = str(dll_path)
        self._eaf: Any = None
        self._handles: dict[str, int] = {}

    def _ensure_dll(self) -> Any:
        if self._eaf is None:
            self._eaf = ctypes.CDLL(self.dll_path)
        return self._eaf

    def open_by_sn(self, sn_map: dict[str, str]) -> dict[str, int]:
        eaf = self._ensure_dll()
        sn_to_role = {str(sn): str(role) for role, sn in sn_map.items()}
        n = int(eaf.EAFGetNum())
        if n < 0:
            raise RuntimeError(f"EAFGetNum failed with rc={n}")
        opened_matched: dict[str, int] = {}
        opened_dids: list[int] = []
        detected_sns: list[str] = []
        try:
            for i in range(n):
                did = ctypes.c_int(-1)
                rc = int(eaf.EAFGetID(i, ctypes.byref(did)))
                if rc != 0:
                    raise RuntimeError(f"EAFGetID({i}) failed with rc={rc}")
                rc = int(eaf.EAFOpen(did.value))
                if rc != 0:
                    raise RuntimeError(f"EAFOpen(id={did.value}) failed with rc={rc}")
                opened_dids.append(int(did.value))

                sn = EAF_ID()
                rc = int(eaf.EAFGetSerialNumber(did.value, ctypes.byref(sn)))
                if rc != 0:
                    raise RuntimeError(f"EAFGetSerialNumber(id={did.value}) failed with rc={rc}")
                sn_hex = bytes(sn.id).hex()
                detected_sns.append(sn_hex)
                if sn_hex in sn_to_role:
                    role = sn_to_role[sn_hex]
                    if role in opened_matched:
                        raise RuntimeError(f"Duplicate motor serial {sn_hex} for role '{role}'")
                    opened_matched[role] = int(did.value)
                else:
                    eaf.EAFClose(did.value)
                    opened_dids.remove(int(did.value))

            missing = [r for r in sn_map if r not in opened_matched]
            if missing:
                raise RuntimeError(
                    f"Missing EAF motor(s) {missing}; expected={sn_map}, detected={detected_sns}"
                )
            self._handles = dict(opened_matched)
            return dict(self._handles)
        except BaseException:
            for did in opened_dids:
                try:
                    eaf.EAFClose(did)
                except Exception:
                    pass
            self._handles.clear()
            raise

    def get_pos(self, role: str) -> int:
        eaf = self._ensure_dll()
        did = self._handles[role]
        p = ctypes.c_int(-1)
        rc = int(eaf.EAFGetPosition(did, ctypes.byref(p)))
        if rc != 0:
            raise RuntimeError(f"EAFGetPosition({role}) failed with rc={rc}")
        return int(p.value)

    def reset_pos(self, role: str, value: int) -> int:
        eaf = self._ensure_dll()
        did = self._handles[role]
        rc = int(eaf.EAFResetPosition(did, int(value)))
        if rc != 0:
            raise RuntimeError(f"EAFResetPosition({role}, {value}) failed with rc={rc}")
        return self.get_pos(role)

    def get_temp(self, role: str) -> float:
        eaf = self._ensure_dll()
        did = self._handles[role]
        t = ctypes.c_float(-999.0)
        rc = int(eaf.EAFGetTemp(did, ctypes.byref(t)))
        if rc != 0:
            raise RuntimeError(f"EAFGetTemp({role}) failed with rc={rc}")
        return round(float(t.value), 2)

    def move_raw(self, role: str, target: int, timeout_s: float = 20.0) -> tuple[int, str]:
        eaf = self._ensure_dll()
        did = self._handles[role]
        tgt = int(target)
        rc = int(eaf.EAFMove(did, tgt))
        if rc != 0:
            raise RuntimeError(f"EAFMove({role}, {tgt}) failed with rc={rc}")

        t0 = time.monotonic()
        mv, hc = ctypes.c_bool(True), ctypes.c_bool(False)
        while time.monotonic() - t0 < float(timeout_s):
            rc_mv = int(eaf.EAFIsMoving(did, ctypes.byref(mv), ctypes.byref(hc)))
            if rc_mv != 0:
                try:
                    eaf.EAFStop(did)
                except Exception:
                    pass
                raise RuntimeError(f"EAFIsMoving({role}) failed with rc={rc_mv}")
            if not mv.value:
                break
            time.sleep(0.04)
        else:
            try:
                eaf.EAFStop(did)
            finally:
                raise TimeoutError(f"{role} move timeout to {tgt}")

        err = EAF_ERROR_MSG()
        rc_err = int(eaf.EAFGetErrorCode(did, ctypes.byref(err)))
        if rc_err != 0:
            raise RuntimeError(f"EAFGetErrorCode({role}) failed with rc={rc_err}")
        time.sleep(0.10)
        code = err.motor_error_code.decode("ascii", errors="replace").rstrip("\x00")
        return self.get_pos(role), code

    def close(self) -> None:
        if not self._handles:
            return
        eaf = self._eaf
        for did in list(self._handles.values()):
            if eaf is not None:
                try:
                    eaf.EAFClose(did)
                except Exception:
                    pass
        self._handles.clear()


class MockEafBackend:
    """In-memory EAFN simulator with backlash, error-plan, and timeout injection."""

    def __init__(
        self,
        cfg: dict[str, Any],
        initial_pos: dict[str, int] | None = None,
        backlash: dict[str, float] | None = None,
        error_plan: dict[str, list[str]] | Callable[[str, int, int], str] | None = None,
        fail_move_error: str | dict[str, str] | None = None,
    ):
        self.cfg = cfg
        motors = cfg.get("motors", {})
        self._pos: dict[str, int] = {}
        self._backlash: dict[str, float] = {}
        self._slack: dict[str, float] = {}
        for role, mcfg in motors.items():
            default_pos = int(mcfg.get("soft_min", 0))
            self._pos[role] = int(initial_pos[role]) if initial_pos and role in initial_pos else default_pos
            bl = float(backlash[role]) if backlash and role in backlash else float(mcfg.get("backlash_steps_measured", 0.0) or 0.0)
            self._backlash[role] = bl
            self._slack[role] = 0.0

        self._error_plan = error_plan
        self._fail_move_error = fail_move_error
        self._handles: dict[str, int] = {}
        self._move_counts: dict[str, int] = {}
        self.move_history: list[tuple[str, int]] = []
        self.stop_calls: list[str] = []
        self.temps: dict[str, float] = {role: 25.0 for role in motors}
        self.closed = False
        self.close_count = 0
        self.open_count = 0

    def open_by_sn(self, sn_map: dict[str, str]) -> dict[str, int]:
        motors = self.cfg.get("motors", {})
        opened: dict[str, int] = {}
        try:
            for idx, (role, expected_sn) in enumerate(sn_map.items(), start=1):
                actual_sn = str(motors.get(role, {}).get("sn", ""))
                if not actual_sn or actual_sn != str(expected_sn):
                    raise RuntimeError(f"Mock motor '{role}' SN={expected_sn!r} not found (cfg={actual_sn!r})")
                opened[role] = idx
            self._handles = dict(opened)
            self.closed = False
            self.open_count += 1
            return dict(self._handles)
        except BaseException:
            self._handles.clear()
            raise

    def get_pos(self, role: str) -> int:
        if role not in self._handles:
            raise RuntimeError(f"Motor '{role}' is not open")
        return int(self._pos[role])

    def reset_pos(self, role: str, value: int) -> int:
        if role not in self._handles:
            raise RuntimeError(f"Motor '{role}' is not open")
        self._pos[role] = int(value)
        return int(self._pos[role])

    def get_temp(self, role: str) -> float:
        if role not in self._handles:
            raise RuntimeError(f"Motor '{role}' is not open")
        return round(float(self.temps.get(role, 25.0)), 2)

    def move_raw(self, role: str, target: int, timeout_s: float = 20.0) -> tuple[int, str]:
        if role not in self._handles:
            raise RuntimeError(f"Motor '{role}' is not open")
        tgt = int(target)
        call_idx = self._move_counts.get(role, 0)
        self._move_counts[role] = call_idx + 1
        self.move_history.append((role, tgt))

        code = "E0"
        if callable(self._error_plan):
            code = str(self._error_plan(role, tgt, call_idx))
        elif isinstance(self._error_plan, dict) and role in self._error_plan:
            plan = self._error_plan[role]
            if call_idx < len(plan):
                code = str(plan[call_idx])
        if isinstance(self._fail_move_error, dict) and role in self._fail_move_error:
            code = str(self._fail_move_error[role])
        elif isinstance(self._fail_move_error, str):
            code = self._fail_move_error

        if code == "TIMEOUT":
            self.stop_calls.append(role)
            raise TimeoutError(f"{role} move timeout to {tgt}")
        if code == "SDK_ERR":
            raise RuntimeError(f"EAFMove({role}, {tgt}) failed with SDK rc=-1")

        delta = float(tgt - self._pos[role])
        bl = self._backlash.get(role, 0.0)
        if bl > 0.0:
            if delta > 0:
                self._slack[role] = min(bl, self._slack[role] + delta)
            elif delta < 0:
                self._slack[role] = max(0.0, self._slack[role] + delta)
        self._pos[role] = tgt
        return int(self._pos[role]), code

    def close(self) -> None:
        self.close_count += 1
        self.closed = True
        self._handles.clear()


def _load_snapshot_json() -> dict[str, Any]:
    repo_snap = pathlib.Path(__file__).resolve().parent.parent / "configs" / "rig_devices.p16gen2.snapshot.json"
    if repo_snap.is_file():
        return json.loads(repo_snap.read_text(encoding="utf-8"))
    try:
        res = importlib.resources.files("configs").joinpath("rig_devices.p16gen2.snapshot.json")
        return json.loads(res.read_text(encoding="utf-8"))
    except Exception as exc:
        raise FileNotFoundError(
            f"Snapshot rig config not found at {repo_snap} or package resources: {exc}"
        ) from exc


def _validate_rig_config(cfg: dict[str, Any]) -> None:
    motors = cfg.get("motors")
    if not isinstance(motors, dict):
        raise ValueError("Invalid rig config: missing 'motors' mapping")
    for role in ("zoom", "focus"):
        mcfg = motors.get(role)
        if not isinstance(mcfg, dict):
            raise ValueError(f"Invalid rig config: missing motor role '{role}'")
        sn = str(mcfg.get("sn", "") or "").strip()
        if not sn:
            raise ValueError(f"Invalid rig config: missing serial number for '{role}'")
        for key in ("soft_min", "soft_max", "overshoot_dir", "overshoot_steps"):
            if key not in mcfg:
                raise ValueError(f"Invalid rig config: missing '{key}' for '{role}'")


def load_rig_config(
    cfg_path: str | os.PathLike[str] | None = None,
    *,
    allow_snapshot: bool = False,
) -> dict[str, Any]:
    """Load rig device configuration with explicit precedence.

    Precedence:
      1. Explicit ``cfg_path`` (missing raises ``FileNotFoundError``).
      2. ``LF_RIG_DEVICES_JSON`` environment variable (missing raises ``FileNotFoundError``).
      3. Field config ``C:\\Users\\Thinkpad\\zwo_eaf_sdk\\rig_devices.json``.
      4. Repo snapshot ``configs/rig_devices.p16gen2.snapshot.json`` ONLY when
         ``allow_snapshot=True``.
    """
    if cfg_path is not None and str(cfg_path).strip() != "":
        p = pathlib.Path(cfg_path)
        if not p.is_file():
            raise FileNotFoundError(f"Explicit rig config not found: {p}")
        cfg = json.loads(p.read_text(encoding="utf-8"))
        _validate_rig_config(cfg)
        return cfg

    env_path = os.environ.get("LF_RIG_DEVICES_JSON", "").strip()
    if env_path:
        p = pathlib.Path(env_path)
        if not p.is_file():
            raise FileNotFoundError(f"LF_RIG_DEVICES_JSON config not found: {p}")
        cfg = json.loads(p.read_text(encoding="utf-8"))
        _validate_rig_config(cfg)
        return cfg

    field_p = pathlib.Path(CFG_PATH)
    if field_p.is_file():
        cfg = json.loads(field_p.read_text(encoding="utf-8"))
        _validate_rig_config(cfg)
        return cfg

    if allow_snapshot:
        cfg = _load_snapshot_json()
        _validate_rig_config(cfg)
        return cfg

    raise FileNotFoundError(
        f"Field rig config not found at {field_p} (set LF_RIG_DEVICES_JSON or pass cfg_path)"
    )


class DualRigController:
    """Safe dual-axis EAFN controller enforcing soft limits and single-direction overshoot."""

    def __init__(
        self,
        cfg_path: str | os.PathLike[str] | None = None,
        *,
        backend: EAFBackend | None = None,
        mock: bool = False,
        dll_path: str | os.PathLike[str] = DLL_PATH,
    ):
        self._lock = threading.RLock()
        self.mock = bool(mock)
        self.cfg = load_rig_config(cfg_path, allow_snapshot=self.mock)
        if backend is not None:
            self._backend: EAFBackend = backend
        elif self.mock:
            self._backend = MockEafBackend(self.cfg)
        else:
            self._backend = ZwoEafDllBackend(dll_path=dll_path)

        sn_map = {role: str(self.cfg["motors"][role]["sn"]) for role in ("zoom", "focus")}
        self.handles: dict[str, int] = self._backend.open_by_sn(sn_map)
        self._closed = False

    def __enter__(self) -> DualRigController:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed or not self.handles:
            raise RuntimeError("DualRigController is closed")

    def soft_limits(self, role: str) -> tuple[int, int]:
        mcfg = self.cfg["motors"][role]
        return int(mcfg["soft_min"]), int(mcfg["soft_max"])

    def overshoot_safe_max(self, role: str) -> int:
        mcfg = self.cfg["motors"][role]
        if "overshoot_safe_max" in mcfg:
            return int(mcfg["overshoot_safe_max"])
        return int(mcfg["soft_max"]) - int(mcfg["overshoot_steps"])

    def get_pos(self, role: str) -> int:
        with self._lock:
            self._ensure_open()
            return self._backend.get_pos(role)

    def get_temp(self, role: str) -> float:
        with self._lock:
            self._ensure_open()
            return self._backend.get_temp(role)

    def _move_raw(self, role: str, target: int, timeout_s: float = 20.0) -> tuple[int, str]:
        with self._lock:
            self._ensure_open()
            return self._backend.move_raw(role, int(target), timeout_s=timeout_s)

    def move_safe(self, role: str, target: int, use_overshoot: bool = True) -> tuple[int, str]:
        with self._lock:
            self._ensure_open()
            mcfg = self.cfg["motors"][role]
            lo, hi = int(mcfg["soft_min"]), int(mcfg["soft_max"])
            tgt = int(target)
            if not (lo <= tgt <= hi):
                raise ValueError(f"{role} target {tgt} out of calibrated soft limits [{lo}, {hi}]")
            if use_overshoot:
                ov = int(mcfg["overshoot_steps"])
                odir = int(mcfg["overshoot_dir"])
                cur = self._backend.get_pos(role)
                if odir > 0:
                    hard_raw = mcfg.get("hard_stop_70mm_est", mcfg.get("clutch_stop_near_est", hi + 100))
                    hard_cap = int(hard_raw) - 100
                    pre = min(hard_cap, tgt + odir * ov)
                elif odir < 0:
                    hard_raw = mcfg.get("hard_stop_200mm_est", mcfg.get("clutch_stop_inf_est", lo - 100))
                    hard_cap = int(hard_raw) + 100
                    pre = max(hard_cap, lo, tgt + odir * ov)
                else:
                    pre = tgt

                if ((odir > 0 and cur < pre) or (odir < 0 and cur > pre)) and pre != tgt:
                    pre_pos, pre_code = self._backend.move_raw(role, pre)
                    if pre_code != "E0":
                        raise RuntimeError(
                            f"{role} overshoot pre-leg to {pre} failed with code {pre_code!r} at pos={pre_pos}"
                        )
            pos, code = self._backend.move_raw(role, tgt)
            if code != "E0":
                raise RuntimeError(f"{role} move to {tgt} failed with code {code!r} at pos={pos}")
            return pos, code

    def status(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            self._ensure_open()
            return {
                r: {
                    "pos": self._backend.get_pos(r),
                    "temp_c": self._backend.get_temp(r),
                    "soft_limits": [
                        int(self.cfg["motors"][r]["soft_min"]),
                        int(self.cfg["motors"][r]["soft_max"]),
                    ],
                }
                for r in sorted(self.handles.keys())
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            try:
                self._backend.close()
            finally:
                self.handles.clear()
                self._closed = True


class RealRigHardware:
    """Calibration-only raw motor interface exposing ``reset_pos`` and edge probing.

    Kept separate from :class:`DualRigController` so normal measurement scripts
    cannot bypass calibrated soft limits or accidentally reset step counters.
    """

    def __init__(
        self,
        zoom_sn: str,
        focus_sn: str,
        *,
        backend: EAFBackend | None = None,
        dll_path: str | os.PathLike[str] = DLL_PATH,
    ):
        self._lock = threading.RLock()
        self._backend: EAFBackend = backend if backend is not None else ZwoEafDllBackend(dll_path=dll_path)
        self.handles = self._backend.open_by_sn({"zoom": str(zoom_sn), "focus": str(focus_sn)})
        self._closed = False

    def get_pos(self, role: str) -> int:
        with self._lock:
            return self._backend.get_pos(role)

    def reset_pos(self, role: str, value: int) -> int:
        with self._lock:
            return self._backend.reset_pos(role, int(value))

    def get_temp(self, role: str) -> float:
        with self._lock:
            return self._backend.get_temp(role)

    def move_sync(self, role: str, target: int, timeout_s: float = 20.0) -> tuple[int, str]:
        with self._lock:
            tgt = int(max(0, min(60000, int(target))))
            return self._backend.move_raw(role, tgt, timeout_s=timeout_s)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            try:
                self._backend.close()
            finally:
                self.handles.clear()
                self._closed = True


def read_motors_readonly(
    cfg_path: str | os.PathLike[str] | None = None,
    *,
    mock: bool = False,
) -> dict[str, Any]:
    """Read current motor positions/temperatures cleanly without mutating positions."""
    try:
        with DualRigController(cfg_path=cfg_path, mock=mock) as rig:
            return {"ok": True, "motors": rig.status(), "error": ""}
    except Exception as exc:
        return {"ok": False, "motors": {}, "error": str(exc)}
