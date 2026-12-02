"""Unit tests for lf_common.rig."""

from __future__ import annotations

import ctypes
import json
import pathlib
import subprocess
import sys
import threading
import time

import pytest

from lf_common.rig import (
    DualRigController,
    MockEafBackend,
    RealRigHardware,
    ZwoEafDllBackend,
    load_rig_config,
    read_motors_readonly,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SNAPSHOT_PATH = REPO_ROOT / "configs" / "rig_devices.p16gen2.snapshot.json"


def _load_snapshot() -> dict:
    return json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))


def test_1130_snapshot_exact_trajectories_and_soft_limits():
    cfg = _load_snapshot()
    backend = MockEafBackend(cfg, initial_pos={"zoom": 35000, "focus": 33000})
    with DualRigController(cfg_path=SNAPSHOT_PATH, backend=backend) as rig:
        # Zoom to 36855: hard_cap = 36970 - 100 = 36870 -> pre=36870 -> target=36855 (15-step return)
        pos, code = rig.move_safe("zoom", 36855)
        assert (pos, code) == (36855, "E0")
        assert backend.move_history == [("zoom", 36870), ("zoom", 36855)]

        # Zoom to 36605 (overshoot_safe_max): full 250-step overshoot 36855 -> 36605
        backend.move_history.clear()
        backend.reset_pos("zoom", 35000)
        pos, code = rig.move_safe("zoom", 36605)
        assert (pos, code) == (36605, "E0")
        assert backend.move_history == [("zoom", 36855), ("zoom", 36605)]

        # Focus to 36950: hard_cap = 37450 - 100 = 37350 -> pre=min(37350, 36950+250)=37200 -> 36950
        backend.move_history.clear()
        pos_f, code_f = rig.move_safe("focus", 36950)
        assert (pos_f, code_f) == (36950, "E0")
        assert backend.move_history == [("focus", 37200), ("focus", 36950)]

        # Approaching from above (cur=36855 >= pre=36250) skips pre-leg
        backend.move_history.clear()
        backend.reset_pos("zoom", 36855)
        pos2, code2 = rig.move_safe("zoom", 36000)
        assert (pos2, code2) == (36000, "E0")
        assert backend.move_history == [("zoom", 36000)]

        # Soft limit violations raise ValueError with no movement
        backend.move_history.clear()
        with pytest.raises(ValueError, match="soft limits"):
            rig.move_safe("zoom", 33737)
        with pytest.raises(ValueError, match="soft limits"):
            rig.move_safe("zoom", 36856)
        with pytest.raises(ValueError, match="soft limits"):
            rig.move_safe("focus", 36951)
        assert backend.move_history == []


def test_load_rig_config_precedence_and_missing_explicit(tmp_path: pathlib.Path, monkeypatch):
    missing = tmp_path / "does_not_exist.json"
    monkeypatch.setenv("LF_RIG_DEVICES_JSON", str(SNAPSHOT_PATH))
    # Explicit missing path must fail fast even if env var & snapshot exist
    with pytest.raises(FileNotFoundError, match="Explicit rig config"):
        load_rig_config(missing, allow_snapshot=True)

    # cfg_path=None honors LF_RIG_DEVICES_JSON
    custom_cfg = _load_snapshot()
    custom_cfg["motors"]["zoom"]["soft_min"] = 33800
    env_file = tmp_path / "env_rig.json"
    env_file.write_text(json.dumps(custom_cfg), encoding="utf-8")
    monkeypatch.setenv("LF_RIG_DEVICES_JSON", str(env_file))
    loaded = load_rig_config(None)
    assert loaded["motors"]["zoom"]["soft_min"] == 33800

    # Missing LF_RIG_DEVICES_JSON fails fast
    monkeypatch.setenv("LF_RIG_DEVICES_JSON", str(tmp_path / "missing_env.json"))
    with pytest.raises(FileNotFoundError, match="LF_RIG_DEVICES_JSON"):
        load_rig_config(None, allow_snapshot=True)

    # Without env var or field config, allow_snapshot=False raises FileNotFoundError
    monkeypatch.delenv("LF_RIG_DEVICES_JSON", raising=False)
    monkeypatch.setattr("lf_common.rig.CFG_PATH", str(tmp_path / "no_field.json"))
    with pytest.raises(FileNotFoundError, match="Field rig config"):
        load_rig_config(None, allow_snapshot=False)
    snap_loaded = load_rig_config(None, allow_snapshot=True)
    assert snap_loaded["motors"]["zoom"]["sn"] == "60008053e069f0dc"


def test_preleg_non_e0_aborts_before_final_leg_and_final_non_e0_raises():
    cfg = _load_snapshot()
    # Pre-leg returns E1 -> MUST abort immediately and NOT run final leg
    backend_pre = MockEafBackend(cfg, initial_pos={"zoom": 34000, "focus": 33000}, error_plan={"zoom": ["E1", "E0"]})
    with DualRigController(cfg_path=SNAPSHOT_PATH, backend=backend_pre) as rig:
        with pytest.raises(RuntimeError, match="pre-leg.*E1"):
            rig.move_safe("zoom", 36855)
        assert backend_pre.move_history == [("zoom", 36870)]

    # Pre-leg returns E0, final leg returns E2 -> raises RuntimeError
    backend_fin = MockEafBackend(cfg, initial_pos={"zoom": 34000, "focus": 33000}, error_plan={"zoom": ["E0", "E2"]})
    with DualRigController(cfg_path=SNAPSHOT_PATH, backend=backend_fin) as rig:
        with pytest.raises(RuntimeError, match="36855.*E2"):
            rig.move_safe("zoom", 36855)
        assert backend_fin.move_history == [("zoom", 36870), ("zoom", 36855)]


def test_timeout_triggers_stop_and_raises():
    cfg = _load_snapshot()
    backend = MockEafBackend(cfg, initial_pos={"zoom": 34000, "focus": 33000}, error_plan={"zoom": ["TIMEOUT"]})
    with DualRigController(cfg_path=SNAPSHOT_PATH, backend=backend) as rig:
        with pytest.raises(TimeoutError, match="zoom move timeout"):
            rig.move_safe("zoom", 36855)
        assert backend.stop_calls == ["zoom"]


def test_zwo_backend_partial_open_closes_opened_handles_and_idempotent_close():
    class _FakeDll:
        def __init__(self, fail_second: bool = True):
            self.fail_second = fail_second
            self.closed: list[int] = []
            self.positions = {101: 35000, 102: 33000}

        def EAFGetNum(self) -> int:
            return 2

        def EAFGetID(self, idx: int, out_id) -> int:
            ctypes.cast(out_id, ctypes.POINTER(ctypes.c_int))[0] = 101 + idx
            return 0

        def EAFOpen(self, did: int) -> int:
            if self.fail_second and did == 102:
                return -1
            return 0

        def EAFGetSerialNumber(self, did: int, out_sn) -> int:
            sn_hex = "60008053e069f0dc" if did == 101 else "6000c49e7e82a410"
            raw = bytes.fromhex(sn_hex)
            buf = (ctypes.c_ubyte * 8)(*raw)
            ctypes.memmove(out_sn, buf, 8)
            return 0

        def EAFClose(self, did: int) -> int:
            self.closed.append(did)
            return 0

        def EAFGetPosition(self, did: int, out_pos) -> int:
            ctypes.cast(out_pos, ctypes.POINTER(ctypes.c_int))[0] = self.positions[did]
            return 0

        def EAFResetPosition(self, did: int, val: int) -> int:
            self.positions[did] = val
            return 0

        def EAFGetTemp(self, did: int, out_temp) -> int:
            ctypes.cast(out_temp, ctypes.POINTER(ctypes.c_float))[0] = 24.5
            return 0

        def EAFMove(self, did: int, target: int) -> int:
            self.positions[did] = target
            return 0

        def EAFIsMoving(self, did: int, out_mv, out_hc) -> int:
            ctypes.cast(out_mv, ctypes.POINTER(ctypes.c_bool))[0] = False
            return 0

        def EAFStop(self, did: int) -> int:
            return 0

        def EAFGetErrorCode(self, did: int, out_err) -> int:
            ctypes.memmove(out_err, b"E0\x00\x00\x00\x00", 6)
            return 0

    fake_fail = _FakeDll(fail_second=True)
    be_fail = ZwoEafDllBackend(dll_path="unused.dll")
    be_fail._eaf = fake_fail
    with pytest.raises(RuntimeError, match="EAFOpen"):
        be_fail.open_by_sn({"zoom": "60008053e069f0dc", "focus": "6000c49e7e82a410"})
    assert fake_fail.closed == [101]

    fake_ok = _FakeDll(fail_second=False)
    be_ok = ZwoEafDllBackend(dll_path="unused.dll")
    be_ok._eaf = fake_ok
    be_ok.open_by_sn({"zoom": "60008053e069f0dc", "focus": "6000c49e7e82a410"})
    be_ok.close()
    be_ok.close()  # Idempotent second close
    assert fake_ok.closed == [101, 102]


def test_rlock_serializes_status_during_overshoot_and_separates_reset_pos():
    cfg = _load_snapshot()
    events: list[str] = []

    class _SlowPreBackend(MockEafBackend):
        def move_raw(self, role: str, target: int, timeout_s: float = 20.0) -> tuple[int, str]:
            events.append(f"move_start:{role}:{target}")
            if target == 36870:
                time.sleep(0.08)
            res = super().move_raw(role, target, timeout_s=timeout_s)
            events.append(f"move_end:{role}:{target}")
            return res

        def get_pos(self, role: str) -> int:
            events.append(f"get_pos:{role}")
            return super().get_pos(role)

    backend = _SlowPreBackend(cfg, initial_pos={"zoom": 34000, "focus": 33000})
    with DualRigController(cfg_path=SNAPSHOT_PATH, backend=backend) as rig:
        assert not hasattr(rig, "reset_pos")
        t_move = threading.Thread(target=lambda: rig.move_safe("zoom", 36855))
        t_move.start()
        time.sleep(0.02)
        st = rig.status()
        events.append("status_done")
        t_move.join(timeout=5.0)
        assert st["zoom"]["pos"] == 36855
        # status_done must occur AFTER the entire overshoot + return sequence completed
        idx_end_final = events.index("move_end:zoom:36855")
        idx_status = events.index("status_done")
        assert idx_status > idx_end_final

    # RealRigHardware keeps reset_pos & unguarded move_sync separate for calibrate_rig_limits
    cal_be = MockEafBackend(cfg, initial_pos={"zoom": 1000, "focus": 2000})
    cal = RealRigHardware("60008053e069f0dc", "6000c49e7e82a410", backend=cal_be)
    try:
        assert cal.reset_pos("zoom", 30000) == 30000
        assert cal.move_sync("zoom", 100)[0] == 100
    finally:
        cal.close()


def test_read_motors_readonly_shapes(tmp_path: pathlib.Path, monkeypatch):
    res_ok = read_motors_readonly(mock=True)
    assert res_ok["ok"] is True
    assert res_ok["error"] == ""
    assert set(res_ok["motors"].keys()) == {"focus", "zoom"}

    res_err = read_motors_readonly(cfg_path=tmp_path / "missing.json", mock=False)
    assert res_err == {"ok": False, "motors": {}, "error": res_err["error"]}
    assert "missing.json" in res_err["error"]


def test_python_dash_o_no_assert_side_effects():
    script = """
from lf_common.rig import DualRigController
with DualRigController(mock=True) as rig:
    pos, code = rig.move_safe("zoom", 36855)
    assert (pos, code) == (36855, "E0")
    st = rig.status()
    assert st["zoom"]["pos"] == 36855
"""
    proc = subprocess.run(
        [sys.executable, "-O", "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_eaf_get_temp_nonzero_rc_raises_and_never_publishes_minus_999(monkeypatch):
    class _TempErrDll:
        def EAFGetNum(self) -> int:
            return 2

        def EAFGetID(self, idx: int, out_id) -> int:
            ctypes.cast(out_id, ctypes.POINTER(ctypes.c_int))[0] = 101 + idx
            return 0

        def EAFOpen(self, did: int) -> int:
            return 0

        def EAFGetSerialNumber(self, did: int, out_sn) -> int:
            sn_hex = "60008053e069f0dc" if did == 101 else "6000c49e7e82a410"
            raw = bytes.fromhex(sn_hex)
            buf = (ctypes.c_ubyte * 8)(*raw)
            ctypes.memmove(out_sn, buf, 8)
            return 0

        def EAFClose(self, did: int) -> int:
            return 0

        def EAFGetPosition(self, did: int, out_pos) -> int:
            ctypes.cast(out_pos, ctypes.POINTER(ctypes.c_int))[0] = 35000
            return 0

        def EAFGetTemp(self, did: int, out_temp) -> int:
            # Simulate DLL leaving -999.0 in out_temp while returning error rc=-1
            ctypes.cast(out_temp, ctypes.POINTER(ctypes.c_float))[0] = -999.0
            return -1

    be = ZwoEafDllBackend(dll_path="unused.dll")
    be._eaf = _TempErrDll()
    with DualRigController(cfg_path=SNAPSHOT_PATH, backend=be) as rig:
        with pytest.raises(RuntimeError, match="EAFGetTemp.*rc=-1"):
            rig.get_temp("zoom")
        with pytest.raises(RuntimeError, match="EAFGetTemp.*rc=-1"):
            rig.status()

    # Verify read_motors_readonly reports ok=False rather than publishing -999.0
    fake_dll = _TempErrDll()
    monkeypatch.setattr("lf_common.rig.ZwoEafDllBackend._ensure_dll", lambda self: fake_dll)
    res = read_motors_readonly(cfg_path=SNAPSHOT_PATH, mock=False)
    assert res["ok"] is False
    assert res["motors"] == {}
    assert "EAFGetTemp" in res["error"]
