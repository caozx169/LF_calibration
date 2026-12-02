"""Safe dual-EAFN + MARS-6500 controller enforcing calibrated soft limits and single-direction overshoot."""
import ctypes, json, os, sys, time, types
import numpy as np

SDK_DIR = r"C:\Users\Thinkpad\zwo_eaf_sdk"
CFG_PATH = os.path.join(SDK_DIR, "rig_devices.json")
DLL_PATH = os.path.join(SDK_DIR, "EAF_focuser.dll")


class EAF_ID(ctypes.Structure):
    _fields_ = [("id", ctypes.c_ubyte * 8)]


class EAF_ERROR_MSG(ctypes.Structure):
    _fields_ = [("motor_error_code", ctypes.c_char * 3), ("battery_error_code", ctypes.c_char * 3)]


class DualRigController:
    def __init__(self, cfg_path=CFG_PATH):
        with open(cfg_path, "r", encoding="utf-8") as f:
            self.cfg = json.load(f)
        self.eaf = ctypes.CDLL(DLL_PATH)
        self.handles = {}
        self._open_motors()

    def _open_motors(self):
        n = self.eaf.EAFGetNum()
        sn_to_role = {v["sn"]: k for k, v in self.cfg["motors"].items()}
        for i in range(n):
            did = ctypes.c_int(-1)
            assert self.eaf.EAFGetID(i, ctypes.byref(did)) == 0
            assert self.eaf.EAFOpen(did.value) == 0
            sn = EAF_ID()
            assert self.eaf.EAFGetSerialNumber(did.value, ctypes.byref(sn)) == 0
            s = bytes(sn.id).hex()
            if s in sn_to_role:
                self.handles[sn_to_role[s]] = did.value
            else:
                self.eaf.EAFClose(did.value)

    def get_pos(self, role):
        p = ctypes.c_int(-1)
        assert self.eaf.EAFGetPosition(self.handles[role], ctypes.byref(p)) == 0
        return p.value

    def get_temp(self, role):
        t = ctypes.c_float(-999.0)
        self.eaf.EAFGetTemp(self.handles[role], ctypes.byref(t))
        return round(float(t.value), 2)

    def _move_raw(self, role, target, timeout_s=20.0):
        did = self.handles[role]
        assert self.eaf.EAFMove(did, int(target)) == 0
        t0 = time.time()
        mv, hc = ctypes.c_bool(True), ctypes.c_bool(False)
        while time.time() - t0 < timeout_s:
            self.eaf.EAFIsMoving(did, ctypes.byref(mv), ctypes.byref(hc))
            if not mv.value:
                break
            time.sleep(0.04)
        else:
            self.eaf.EAFStop(did)
            raise TimeoutError(f"{role} move timeout to {target}")
        err = EAF_ERROR_MSG()
        self.eaf.EAFGetErrorCode(did, ctypes.byref(err))
        time.sleep(0.10)
        return self.get_pos(role), err.motor_error_code.decode("ascii", errors="replace")

    def move_safe(self, role, target, use_overshoot=True):
        mcfg = self.cfg["motors"][role]
        lo, hi = int(mcfg["soft_min"]), int(mcfg["soft_max"])
        target = int(target)
        if not (lo <= target <= hi):
            raise ValueError(f"{role} target {target} out of calibrated soft limits [{lo}, {hi}]")
        if use_overshoot:
            ov = int(mcfg["overshoot_steps"])
            odir = int(mcfg["overshoot_dir"])
            cur = self.get_pos(role)
            # Approach target from the odir side; clamp temporary overshoot point inside safe hard ceiling
            hard_cap = int(mcfg.get("hard_stop_70mm_est", mcfg.get("clutch_stop_near_est"))) - 100
            pre = min(hard_cap, target + odir * ov) if odir > 0 else max(lo, target + odir * ov)
            if (odir > 0 and cur < pre) or (odir < 0 and cur > pre):
                if pre != target:
                    self._move_raw(role, pre)
        return self._move_raw(role, target)

    def status(self):
        return {
            r: {
                "pos": self.get_pos(r),
                "temp_c": self.get_temp(r),
                "soft_limits": [self.cfg["motors"][r]["soft_min"], self.cfg["motors"][r]["soft_max"]],
            }
            for r in sorted(self.handles.keys())
        }

    def close(self):
        for did in list(self.handles.values()):
            self.eaf.EAFClose(did)
        self.handles.clear()


if __name__ == "__main__":
    rig = DualRigController()
    try:
        print(json.dumps(rig.status(), indent=2))
    finally:
        rig.close()
