"""Autonomous optical calibration for dual ZWO EAFN zoom/focus limits and backlash.

Uses MARS-6500 real-time macro-block images (compatible with both 13x13 and 9x9 MLAs) to:
  1. Safely center EAFN step counters away from [0, 60000] if needed.
  2. Auto-expose the static scene into a clean unsaturated Mono12 window.
  3. Optically detect Nikon 70-200E zoom hard stops (200 mm & 70 mm) via inter-frame
     radial scale + MAD drop, immediately relieving torque and accounting for silent
     end-stop slip in post-touch coordinates.
  4. Measure zoom backlash automatically by comparing +overshoot vs reverse approach.
  5. Verify zero-slip repeatability across the full zoom soft range [soft_min, soft_max].
  6. Optically detect focus infinity and near-MFD planetary clutch stops via MAD_full
     drop to the static noise floor, compute post-touch coordinates, locate current
     scene sharpness peak, and verify 2 full-range cycles with zero clutch slip.
  7. Atomically update rig_devices.json (preserving camera network metadata) and write a
     timestamped calibration audit JSON.

Run with --mock to verify the full algorithm offline without hardware.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if not (_HERE / "lf_common").is_dir():
    _REPO = _HERE.parent.parent
    if (_REPO / "lf_common").is_dir() and str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))

from lf_common.camera import (  # noqa: E402
    CameraBackend,
    DahengCameraBackend,
    configure_mars_mono12,
    resolve_mars_serial,
)
from lf_common.io import macro_upright, write_json_atomic  # noqa: E402
from lf_common.rig import (  # noqa: E402
    CFG_PATH as _CFG_PATH,
    DLL_PATH as _DLL_PATH,
    EAF_ERROR_MSG,
    EAF_ID,
    EAFBackend,
    RealRigHardware as _BaseRealRigHardware,
    SDK_DIR as _SDK_DIR,
)

SDK_DIR = pathlib.Path(_SDK_DIR)
DEFAULT_CFG_PATH = pathlib.Path(_CFG_PATH)
DEFAULT_DLL_PATH = pathlib.Path(_DLL_PATH)

DEFAULT_ZOOM_SN = "60008053e069f0dc"
DEFAULT_FOCUS_SN = "6000c49e7e82a410"


def robust_mad(a: np.ndarray, b: np.ndarray, crop: float = 0.15, keep_frac: float = 0.85) -> float:
    """Trimmed mean |a-b| on central (1-2*crop) ROI, rejecting top dynamic outliers (displays, passersby)."""
    h, w = a.shape
    y0, y1 = int(crop * h), int((1.0 - crop) * h)
    x0, x1 = int(crop * w), int((1.0 - crop) * w)
    d = np.abs(a[y0:y1, x0:x1] - b[y0:y1, x0:x1]).ravel()
    k = max(1, int(keep_frac * len(d)))
    return float(np.mean(np.partition(d, k - 1)[:k]))


def sharpness(img: np.ndarray) -> tuple[float, float]:
    """Return (Tenengrad, Laplacian variance) on central 70% ROI."""
    h, w = img.shape
    roi = img[int(0.15 * h) : int(0.85 * h), int(0.15 * w) : int(0.85 * w)].astype(np.float64)
    gx_a = roi[:, 2:] - roi[:, :-2]
    gy_a = roi[2:, :] - roi[:-2, :]
    ten = float(np.mean(gx_a[1:-1, :] ** 2 + gy_a[:, 1:-1] ** 2))
    lap = roi[2:, 1:-1] + roi[:-2, 1:-1] + roi[1:-1, 2:] + roi[1:-1, :-2] - 4.0 * roi[1:-1, 1:-1]
    return ten, float(np.var(lap))


def est_scale(ref: np.ndarray, cur: np.ndarray, s_lo: float = 0.90, s_hi: float = 1.12) -> tuple[float, float]:
    """Estimate radial magnification ratio s (cur(c + s*(x-c)) ~= ref(x)) via coarse-to-fine NCC."""
    h, w = ref.shape
    cy, cx = h * 0.5, w * 0.5
    pad_y = max(20, int(0.16 * h))
    pad_x = max(20, int(0.16 * w))
    stride = max(2, int(round(min(h, w) / 180.0)))
    ys = np.arange(pad_y, h - pad_y, stride, dtype=np.float64)
    xs = np.arange(pad_x, w - pad_x, stride, dtype=np.float64)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    pr = ref[yy.astype(int), xx.astype(int)].astype(np.float64)
    pr -= pr.mean()
    pr_n = float(np.linalg.norm(pr)) + 1e-9

    def eval_s(s: float) -> float:
        fy = cy + (yy - cy) * s
        fx = cx + (xx - cx) * s
        y0 = np.clip(np.floor(fy).astype(int), 0, h - 2)
        x0 = np.clip(np.floor(fx).astype(int), 0, w - 2)
        wy = fy - y0
        wx = fx - x0
        val = (
            (1.0 - wy) * (1.0 - wx) * cur[y0, x0]
            + (1.0 - wy) * wx * cur[y0, x0 + 1]
            + wy * (1.0 - wx) * cur[y0 + 1, x0]
            + wy * wx * cur[y0 + 1, x0 + 1]
        )
        val -= val.mean()
        return float(np.sum(pr * val) / (pr_n * (float(np.linalg.norm(val)) + 1e-9)))

    grid = np.linspace(s_lo, s_hi, 49)
    scores = [eval_s(float(s)) for s in grid]
    best_s = float(grid[int(np.argmax(scores))])
    grid2 = np.linspace(best_s - 0.006, best_s + 0.006, 25)
    scores2 = [eval_s(float(s)) for s in grid2]
    ib = int(np.argmax(scores2))
    best_s2 = float(grid2[ib])
    grid3 = np.linspace(best_s2 - 0.001, best_s2 + 0.001, 21)
    scores3 = [eval_s(float(s)) for s in grid3]
    ib3 = int(np.argmax(scores3))
    return float(grid3[ib3]), float(scores3[ib3])


class RealRigHardware:
    def __init__(
        self,
        zoom_sn: str,
        focus_sn: str,
        mla_block: int = 13,
        exp_ms: float | None = None,
        dll_path: pathlib.Path = DEFAULT_DLL_PATH,
        *,
        serial: str | None = None,
        rig_backend: EAFBackend | None = None,
        cam_backend: CameraBackend | None = None,
    ):
        self.mla_block = int(mla_block)
        self.expected_sn = resolve_mars_serial(serial=serial, mla_block=self.mla_block)
        self._rig = _BaseRealRigHardware(
            zoom_sn=zoom_sn,
            focus_sn=focus_sn,
            backend=rig_backend,
            dll_path=dll_path,
        )
        self.handles: dict[str, int] = self._rig.handles
        self._cam: CameraBackend = cam_backend if cam_backend is not None else DahengCameraBackend()
        self.cam_meta: dict[str, Any] = {}
        try:
            self._open_camera(exp_ms)
        except BaseException:
            self.close()
            raise

    def _open_camera(self, exp_ms: float | None) -> None:
        info = self._cam.open(
            serial=self.expected_sn,
            model_contains="MARS" if not self.expected_sn else None,
            allow_index_fallback=False,
        )
        meta = configure_mars_mono12(
            self._cam,
            exp_ms=exp_ms,
            black_level=80.0,
            gain_db=0.0,
            reverse_xy=False,
            auto_expose=(exp_ms is None),
        )
        self.cam_meta = {
            "model": meta.get("model") or str(info.get("model_name", "")),
            "sn": meta.get("sn") or str(info.get("sn", "")),
            "width": int(meta.get("width", info.get("width", 0))),
            "height": int(meta.get("height", info.get("height", 0))),
            "exp_ms": round(float(meta["exp_ms"]), 2),
        }

    def _grab_raw(self) -> np.ndarray:
        self._cam.stream_on()
        try:
            res = self._cam.get_image(timeout_ms=3000)
            if res.is_timeout or res.is_incomplete or res.data is None:
                raise RuntimeError("Failed to grab frame from MARS-6500")
            return res.data.copy()
        finally:
            self._cam.stream_off()

    def grab_macro(self) -> np.ndarray:
        arr = self._grab_raw()
        return macro_upright(arr, p=self.mla_block, flip180=False)

    def get_pos(self, role: str) -> int:
        return self._rig.get_pos(role)

    def reset_pos(self, role: str, value: int) -> int:
        return self._rig.reset_pos(role, value)

    def get_temp(self, role: str) -> float:
        return self._rig.get_temp(role)

    def move_sync(self, role: str, target: int, timeout_s: float = 20.0) -> tuple[int, str]:
        return self._rig.move_sync(role, target, timeout_s=timeout_s)

    def close(self) -> None:
        try:
            self._cam.close()
        except Exception:
            pass
        try:
            self._rig.close()
        except Exception:
            pass


class MockRigHardware:
    """Physically faithful synthetic rig with hard stops, clutch slip, and backlash."""

    def __init__(self):
        self.rng = np.random.default_rng(42)
        self.h, self.w = 260, 340
        yy, xx = np.mgrid[0 : self.h, 0 : self.w]
        self.base_img = (
            1200.0
            + 550.0 * np.sign(np.sin(2 * math.pi * xx / 48.0) * np.sin(2 * math.pi * yy / 48.0))
            + 300.0 * np.cos(2 * math.pi * xx / 19.0) * np.sin(2 * math.pi * yy / 23.0)
        )
        # Motor command coordinates vs true physical ring coordinates (starts slightly off-center!)
        self.cmd = {"zoom": 4200, "focus": 52000}
        self.phys = {"zoom": 1700.0, "focus": 1400.0}  # true physical pos inside [0, 3365] and [0, 5850]
        self.span = {"zoom": 3365.0, "focus": 5850.0}
        self.backlash = {"zoom": 36.0, "focus": 28.0}
        self.slack = {"zoom": 0.0, "focus": 0.0}  # slack in [0, backlash], 0 means engaged moving '-'
        self.peak_phys_focus = 1320.0
        self.cam_meta = {
            "model": "MARS-6500-18GTM-TF (MOCK)",
            "sn": "MOCK-CFR24070004",
            "width": 9344,
            "height": 7000,
            "exp_ms": 20.0,
        }

    def get_pos(self, role: str) -> int:
        return int(self.cmd[role])

    def reset_pos(self, role: str, value: int) -> int:
        self.cmd[role] = int(value)
        return self.cmd[role]

    def get_temp(self, role: str) -> float:
        return 25.0

    def move_sync(self, role: str, target: int, timeout_s: float = 20.0) -> tuple[int, str]:
        target = int(max(0, min(60000, target)))
        delta = float(target - self.cmd[role])
        self.cmd[role] = target
        bl = self.backlash[role]
        if delta > 0:
            avail = bl - self.slack[role]
            if delta <= avail:
                self.slack[role] += delta
                eff = 0.0
            else:
                self.slack[role] = bl
                eff = delta - avail
        elif delta < 0:
            avail = self.slack[role]
            if -delta <= avail:
                self.slack[role] += delta
                eff = 0.0
            else:
                self.slack[role] = 0.0
                eff = delta + avail
        else:
            eff = 0.0
        # Clamp physical ring at hard stops / slip clutches (silent slip -> E0!)
        self.phys[role] = float(np.clip(self.phys[role] + eff, 0.0, self.span[role]))
        return self.cmd[role], "E0"

    def grab_macro(self) -> np.ndarray:
        # Radial magnification: phys=0 (200mm) -> f_rel=2.85, phys=3365 (70mm) -> f_rel=1.0
        z_frac = self.phys["zoom"] / self.span["zoom"]
        f_rel = 2.85 * math.exp(-math.log(2.85) * z_frac)
        cy, cx = self.h * 0.5, self.w * 0.5
        yy, xx = np.mgrid[0 : self.h, 0 : self.w].astype(np.float64)
        # Scale around center
        sy = cy + (yy - cy) / (f_rel / 1.7)
        sx = cx + (xx - cx) / (f_rel / 1.7)
        y0 = np.clip(np.floor(sy).astype(int), 0, self.h - 2)
        x0 = np.clip(np.floor(sx).astype(int), 0, self.w - 2)
        wy = sy - y0
        wx = sx - x0
        img = (
            (1.0 - wy) * (1.0 - wx) * self.base_img[y0, x0]
            + (1.0 - wy) * wx * self.base_img[y0, x0 + 1]
            + wy * (1.0 - wx) * self.base_img[y0 + 1, x0]
            + wy * wx * self.base_img[y0 + 1, x0 + 1]
        )
        # Defocus blur increases smoothly with |phys_focus - peak|
        df = abs(self.phys["focus"] - self.peak_phys_focus)
        sigma = 0.4 + 0.0032 * df
        # Simple separable Gaussian blur in numpy
        rad = max(1, int(math.ceil(2.5 * sigma)))
        k = np.exp(-0.5 * (np.arange(-rad, rad + 1) / sigma) ** 2)
        k /= k.sum()
        tmp = np.apply_along_axis(lambda r: np.convolve(np.pad(r, rad, mode="edge"), k, mode="valid"), 1, img)
        blurred = np.apply_along_axis(lambda c: np.convolve(np.pad(c, rad, mode="edge"), k, mode="valid"), 0, tmp)
        return blurred + self.rng.normal(0.0, 0.35, size=blurred.shape)

    def close(self) -> None:
        pass


def grab_clean_macro(hw, static_mad: float, max_wait: int = 8) -> np.ndarray:
    """Grab two consecutive macro frames and reject transient motion (passersby) before accepting."""
    thresh = max(2.8, static_mad * 2.5)
    b = hw.grab_macro()
    for attempt in range(max_wait):
        a = b
        b = hw.grab_macro()
        sm = robust_mad(a, b)
        if sm <= thresh:
            return b
        print(f"      [motion-reject {attempt + 1}/{max_wait}] inter-frame robust_MAD={sm:.2f} > {thresh:.2f} DN, waiting 1.0s...")
        time.sleep(1.0)
        b = hw.grab_macro()
    return b


def ensure_centered_counter(hw, role: str, safe_lo: int = 12000, safe_hi: int = 48000, center: int = 35000) -> dict:
    p0 = hw.get_pos(role)
    if p0 < safe_lo or p0 > safe_hi:
        p1 = hw.reset_pos(role, center)
        print(f"[{role}] Counter {p0} near boundary -> reset to {p1}")
        return {"before": p0, "after": p1, "reset": True}
    print(f"[{role}] Counter {p0} safely centered")
    return {"before": p0, "after": p0, "reset": False}


def calibrate_zoom(hw, static_mad: float, expected_span: int = 3365) -> dict:
    print("\n================ STAGE 1: ZOOM HARD-STOP & BACKLASH CALIBRATION ================")
    z_start = hw.get_pos("zoom")
    # Take clean starting reference approached from + side
    hw.move_sync("zoom", z_start + 150)
    z_ref, _ = hw.move_sync("zoom", z_start)
    m_ref = grab_clean_macro(hw, static_mad)
    print(f"Zoom ref z_ref={z_ref}")

    # 1. Probe 200 mm (tele) hard stop in - direction
    print("  1a. Probing 200 mm hard stop (- direction)...")
    cur_z, cur_m = z_ref, m_ref
    z_200_touch = None
    z_200_last_active = cur_z
    step_size = -150
    for idx in range(60):
        nxt = cur_z + step_size
        pz, ez = hw.move_sync("zoom", nxt)
        mz = grab_clean_macro(hw, static_mad)
        mad = robust_mad(cur_m, mz)
        sc, cc = est_scale(cur_m, mz, 0.98, 1.12)
        ds = sc - 1.0
        min_ds = 0.012 if abs(step_size) >= 120 else 0.0035
        print(f"    TELE[{idx:2d}] z={pz} (d={step_size:+d}, {ez}): scale={sc:.4f} (ds={ds:+.4f}), cc={cc:.4f}, MAD={mad:.2f}")
        if ez != "E0" or (ds < min_ds and mad < max(5.0, static_mad * 5.0)):
            if abs(step_size) >= 100:
                # Back off well past backlash, then re-engage (-) direction so fine -50 sees zero slack
                hw.move_sync("zoom", pz + 300)
                back_z, _ = hw.move_sync("zoom", pz + 180)
                cur_z, cur_m = back_z, grab_clean_macro(hw, static_mad)
                step_size = -50
                continue
            z_200_touch = pz
            z_200_last_active = cur_z
            break
        cur_z, cur_m = pz, mz

    if z_200_touch is None:
        raise RuntimeError("Failed to detect 200 mm zoom hard stop within safety bound")

    # Immediately relieve torque off 200 mm hard stop (+180)
    z_rel, _ = hw.move_sync("zoom", z_200_touch + 180)
    print(f"  -> 200 mm hard stop detected: last_active={z_200_last_active}, touch={z_200_touch} (backed off to {z_rel})")

    # Establish post-200mm-touch mid-anchor for tracking 70mm-touch slip!
    z_mid = z_200_touch + int(expected_span * 0.5)
    hw.move_sync("zoom", z_mid + 250)
    z_mid_pos, _ = hw.move_sync("zoom", z_mid)
    m_mid = grab_clean_macro(hw, static_mad)
    # Measure local scale sensitivity in the SAME (-) direction so zero backlash contaminates slope!
    z_mid_m200, _ = hw.move_sync("zoom", z_mid - 200)
    m_mid_m200 = grab_clean_macro(hw, static_mad)
    sc_m200, _ = est_scale(m_mid, m_mid_m200, 0.98, 1.15)
    # Moving -200 (more tele) must produce clear magnification (~1.05-1.07); <1.02 means gear slip or huge backlash
    if sc_m200 < 1.02:
        raise RuntimeError(
            f"Zoom gear slipped or failed to engage in (-) tele direction at z_mid={z_mid_pos}: "
            f"scale(-200)={sc_m200:.5f} (expected >= 1.02; check C1R gear mesh / coupler set-screw)"
        )
    log_scale_per_step = -math.log(sc_m200) / 200.0
    print(f"  Mid anchor z_mid={z_mid_pos}, scale(-200)={sc_m200:.5f}, log_scale/step={log_scale_per_step:.6f}")

    # 2. Probe 70 mm (wide) hard stop in + direction
    print("  1b. Probing 70 mm hard stop (+ direction)...")
    # First move past backlash to z_mid_pos cleanly in + direction (z_mid_m200 -> z_mid_pos is +200)
    cur_z, _ = hw.move_sync("zoom", z_mid_pos)
    cur_m = grab_clean_macro(hw, static_mad)
    z_70_touch = None
    z_70_last_active = cur_z
    fine_mode = False
    flat_scale_streak = 0
    for idx in range(60):
        dist_from_200 = cur_z - z_200_touch
        if dist_from_200 >= (expected_span - 500):
            fine_mode = True
        delta = 50 if fine_mode else 200
        nxt = cur_z + delta
        pz, ez = hw.move_sync("zoom", nxt)
        mz = grab_clean_macro(hw, static_mad)
        mad = robust_mad(cur_m, mz)
        sc, cc = est_scale(cur_m, mz, 0.88, 1.02)
        ds_neg = 1.0 - sc
        min_ds = 0.012 if delta >= 150 else 0.0035
        print(f"    WIDE[{idx:2d}] z={pz} (d=+{delta}, span~{pz-z_200_touch}, {ez}): scale={sc:.4f} (-ds={ds_neg:+.4f}), cc={cc:.4f}, MAD={mad:.2f}")
        if ds_neg < min_ds:
            flat_scale_streak += 1
        else:
            flat_scale_streak = 0
        hit_stop = (
            ez != "E0"
            or (ds_neg < min_ds and mad < max(5.0, static_mad * 5.0))
            or (fine_mode and flat_scale_streak >= 2 and abs(ds_neg) < 0.0035)
        )
        if hit_stop:
            if delta >= 150:
                hw.move_sync("zoom", pz - 300)
                back_z, _ = hw.move_sync("zoom", pz - 180)
                cur_z, cur_m = back_z, grab_clean_macro(hw, static_mad)
                fine_mode = True
                flat_scale_streak = 0
                continue
            z_70_touch = pz
            z_70_last_active = cur_z
            break
        cur_z, cur_m = pz, mz

    if z_70_touch is None:
        raise RuntimeError("Failed to detect 70 mm zoom hard stop within safety bound")

    # Relieve torque off 70 mm stop (-180)
    hw.move_sync("zoom", z_70_touch - 180)

    # Measure silent slip caused by touching 70 mm hard stop by returning to z_mid (approached from +250!)
    hw.move_sync("zoom", z_mid_pos + 250)
    pz_chk, _ = hw.move_sync("zoom", z_mid_pos)
    m_mid_after = grab_clean_macro(hw, static_mad)
    sc_slip, cc_slip = est_scale(m_mid, m_mid_after, 0.90, 1.12)
    slip_70_steps = -math.log(sc_slip) / log_scale_per_step if abs(log_scale_per_step) > 1e-9 else 0.0
    print(f"  -> 70 mm touch slip check @ z_mid={pz_chk}: scale={sc_slip:.5f} (cc={cc_slip:.5f}) => post-touch shift={slip_70_steps:+.1f} steps")

    # Measure zoom backlash first (at z_mid_pos)
    print("  1c. Measuring zoom backlash (brass gear)...")
    hw.move_sync("zoom", z_mid_pos - 250)
    hw.move_sync("zoom", z_mid_pos)
    m_rev = grab_clean_macro(hw, static_mad)
    sc_rev, _ = est_scale(m_mid_after, m_rev, 0.94, 1.06)
    backlash_est = abs(math.log(sc_rev) / log_scale_per_step) if abs(log_scale_per_step) > 1e-9 else 50.0
    print(f"  -> Measured zoom backlash: scale_rev={sc_rev:.5f} => ~{backlash_est:.1f} steps")

    # Exact post-touch hard-stop coordinates in (-) approach convention (standard +overshoot -> -approach):
    # Immediately after z_200_touch, phys=200mm sat at z_200_touch (moving -).
    # Touching 70mm slipped motor counter by +slip_70_steps, shifting 200mm to z_200_touch + slip_70_steps.
    # At z_70_touch (moving +), phys=70mm sat at z_70_touch, which in (-) approach is z_70_touch - backlash_est.
    hard_200_now = int(round(z_200_touch + slip_70_steps))
    hard_70_now = int(round(z_70_touch - backlash_est))
    span_est = int(hard_70_now - hard_200_now)
    soft_min = hard_200_now + 110
    soft_max = hard_70_now - 115
    overshoot_steps = 250
    overshoot_safe_max = soft_max - overshoot_steps

    print(f"  Post-touch zoom coordinates: hard_200~{hard_200_now}, hard_70~{hard_70_now}, span~{span_est}")
    print(f"  Proposed zoom soft limits: [{soft_min}, {soft_max}] (overshoot_safe_max={overshoot_safe_max})")

    # 3. Verify FULL ZOOM SOFT RANGE zero-slip
    print("  1d. Verifying full zoom soft-range zero-slip...")
    z_test = int(round(0.5 * (soft_min + soft_max)))
    hw.move_sync("zoom", z_test + overshoot_steps)
    hw.move_sync("zoom", z_test)
    m_z0 = grab_clean_macro(hw, static_mad)
    hw.move_sync("zoom", soft_min)
    hw.move_sync("zoom", soft_max)
    hw.move_sync("zoom", z_test + overshoot_steps)
    _, ez_cyc = hw.move_sync("zoom", z_test)
    m_z1 = grab_clean_macro(hw, static_mad)
    sc_cyc, cc_cyc = est_scale(m_z0, m_z1, 0.97, 1.03)
    eq_slip = abs(math.log(sc_cyc) / log_scale_per_step) if abs(log_scale_per_step) > 1e-9 else 0.0
    mad_cyc = robust_mad(m_z0, m_z1)
    print(f"  -> Full soft-range cycle ({z_test} -> {soft_min} -> {soft_max} -> {z_test}, {ez_cyc}): scale={sc_cyc:.5f} (~{eq_slip:.2f} steps), cc={cc_cyc:.5f}, MAD={mad_cyc:.2f}")

    return {
        "hard_stop_200mm_est": hard_200_now,
        "hard_stop_70mm_est": hard_70_now,
        "physical_span_steps": span_est,
        "soft_min": soft_min,
        "soft_max": soft_max,
        "overshoot_dir": 1,
        "overshoot_steps": overshoot_steps,
        "overshoot_safe_max": overshoot_safe_max,
        "backlash_steps_measured": int(round(backlash_est)),
        "verified_full_range_slip_steps": round(eq_slip, 2),
        "verified_full_range_scale": round(sc_cyc, 6),
        "verified_full_range_mad_dn": round(mad_cyc, 3),
        "z_mid_parked": z_test,
    }


def calibrate_focus(hw, static_mad: float, expected_span: int = 5850) -> dict:
    print("\n================ STAGE 2: FOCUS CLUTCH-STOP & ZERO-SLIP CALIBRATION ================")
    cur_f = hw.get_pos("focus")
    cur_m = grab_clean_macro(hw, static_mad)
    t0, l0 = sharpness(cur_m)
    print(f"Focus start f={cur_f}, ten={t0:.2f}, lap={l0:.2f}, static_MAD={static_mad:.2f}")

    flat_thresh = max(1.2, static_mad * 1.8)

    # 1. Probe infinity clutch stop (- direction)
    print("  2a. Probing infinity slip-clutch (- direction)...")
    f_inf_last_active = cur_f
    f_inf_touch = None
    low_streak = 0
    for k in range(80):
        delta = -150
        pf, ef = hw.move_sync("focus", cur_f + delta)
        mf = grab_clean_macro(hw, static_mad)
        mad_full = robust_mad(cur_m, mf)
        tf, lf = sharpness(mf)
        print(f"    INF[{k:2d}] f={pf} ({delta:+d}, {ef}): MAD_full={mad_full:.2f}, ten={tf:.2f}, lap={lf:.2f}")
        if mad_full < flat_thresh:
            low_streak += 1
            if low_streak == 1:
                f_inf_touch = pf
            cur_f, cur_m = pf, mf
            if low_streak >= 2:
                print(f"  -> Infinity clutch stop detected: last_active={f_inf_last_active}, first_flat={f_inf_touch}, parked={cur_f}")
                break
        else:
            low_streak = 0
            f_inf_last_active = pf
            cur_f, cur_m = pf, mf

    if f_inf_touch is None:
        raise RuntimeError("Failed to detect focus infinity clutch stop")

    # Post-inf-touch coordinate of infinity stop is approximately cur_f (since motor slipped at inf)
    f_inf_post = cur_f

    # 2. Sweep + direction to near-MFD clutch stop
    print("  2b. Probing near-MFD slip-clutch (+ direction)...")
    f_near_last_active = cur_f
    f_near_touch = None
    low_streak = 0
    best_ten_scan = -1.0
    best_f_scan = cur_f
    for k in range(60):
        dist_from_inf = cur_f - f_inf_post
        delta = 300 if dist_from_inf < (expected_span - 1400) else 150
        pf, ef = hw.move_sync("focus", cur_f + delta)
        mf = grab_clean_macro(hw, static_mad)
        mad_full = robust_mad(cur_m, mf)
        tf, lf = sharpness(mf)
        if tf > best_ten_scan:
            best_ten_scan = tf
            best_f_scan = pf
        print(f"    NEAR[{k:2d}] f={pf} (+{delta}, dist={pf-f_inf_post}, {ef}): MAD_full={mad_full:.2f}, ten={tf:.2f}, lap={lf:.2f}")
        if dist_from_inf > 2500 and mad_full < flat_thresh:
            low_streak += 1
            if low_streak == 1:
                f_near_touch = pf
            cur_f, cur_m = pf, mf
            if low_streak >= 2:
                print(f"  -> Near-MFD clutch stop detected: last_active={f_near_last_active}, first_flat={f_near_touch}, parked={cur_f}")
                break
        else:
            low_streak = 0
            f_near_last_active = pf
            cur_f, cur_m = pf, mf

    if f_near_touch is None:
        raise RuntimeError("Failed to detect focus near-MFD clutch stop")

    focus_span = int(f_near_last_active - f_inf_post)
    f_near_post = int(cur_f)
    f_inf_est_now = int(f_near_post - focus_span)
    print(f"  Estimated optical focus span = {focus_span} steps")
    print(f"  Post-near-touch coordinates: inf_clutch~{f_inf_est_now}, near_clutch~{f_near_post}")

    # Conservative soft limits: +300 from inf clutch, -500 from near clutch (includes +250 overshoot buffer)
    f_soft_min = f_inf_est_now + 300
    f_soft_max = f_near_post - 500
    overshoot_steps = 250
    if f_soft_max <= f_soft_min + 1000:
        raise RuntimeError(f"Invalid focus soft range [{f_soft_min}, {f_soft_max}]")

    # 3. Re-locate current scene sharpness peak in post-touch coordinates
    print("  2c. Refining current scene sharpness peak inside soft limits...")
    # Estimate shifted peak location (best_f_scan shifted by post-near slip)
    near_slip_est = f_near_post - f_near_last_active
    peak_center = int(np.clip(best_f_scan + near_slip_est, f_soft_min + 200, f_soft_max - 200))
    scan_lo = max(f_soft_min, peak_center - 600)
    scan_hi = min(f_soft_max, peak_center + 600)
    hw.move_sync("focus", min(f_near_post - 100, scan_hi + overshoot_steps))
    bf, bt = peak_center, -1.0
    for f_tgt in range(scan_hi, scan_lo - 1, -100):
        pf, _ = hw.move_sync("focus", f_tgt)
        tf, _ = sharpness(grab_clean_macro(hw, static_mad))
        if tf > bt:
            bf, bt = pf, tf
    # Fine refine +/-120 step 40
    fine_lo = max(f_soft_min, bf - 120)
    fine_hi = min(f_soft_max, bf + 120)
    hw.move_sync("focus", min(f_near_post - 100, fine_hi + overshoot_steps))
    bf2, bt2 = bf, -1.0
    for f_tgt in range(fine_hi, fine_lo - 1, -40):
        pf, _ = hw.move_sync("focus", f_tgt)
        tf, _ = sharpness(grab_clean_macro(hw, static_mad))
        if tf > bt2:
            bf2, bt2 = pf, tf

    hw.move_sync("focus", min(f_near_post - 100, bf2 + overshoot_steps))
    pf_peak, _ = hw.move_sync("focus", bf2)
    m_peak = grab_clean_macro(hw, static_mad)
    t_peak, l_peak = sharpness(m_peak)
    print(f"  Locked scene sharpness peak f_peak={pf_peak}, ten={t_peak:.2f}, lap={l_peak:.2f}")

    # 4. Verify 2 full soft-range cycles for ZERO clutch slip
    print(f"  2d. Verifying 2 full focus soft-range cycles [{f_soft_min}, {f_soft_max}]...")
    max_ten_err_pct = 0.0
    max_mad = 0.0
    for cyc in (1, 2):
        hw.move_sync("focus", f_soft_min)
        hw.move_sync("focus", f_soft_max)
        hw.move_sync("focus", min(f_near_post - 100, pf_peak + overshoot_steps))
        pf_chk, ef_chk = hw.move_sync("focus", pf_peak)
        m_chk = grab_clean_macro(hw, static_mad)
        t_chk, l_chk = sharpness(m_chk)
        err_pct = abs(100.0 * (t_chk / max(t_peak, 1e-9) - 1.0))
        mad_chk = robust_mad(m_peak, m_chk)
        max_ten_err_pct = max(max_ten_err_pct, err_pct)
        max_mad = max(max_mad, mad_chk)
        print(f"    CYCLE {cyc} ({f_soft_min} -> {f_soft_max} -> {pf_chk}, {ef_chk}): ten={t_chk:.2f} ({err_pct:.2f}%), MAD={mad_chk:.2f} DN")

    return {
        "clutch_stop_inf_est": f_inf_est_now,
        "clutch_stop_near_est": f_near_post,
        "physical_span_steps": focus_span,
        "soft_min": f_soft_min,
        "soft_max": f_soft_max,
        "overshoot_dir": 1,
        "overshoot_steps": overshoot_steps,
        "overshoot_safe_max": f_soft_max,
        "scene_peak_ref_step": int(pf_peak),
        "verified_full_range_ten_err_pct": round(max_ten_err_pct, 2),
        "verified_full_range_mad_dn": round(max_mad, 3),
    }


def build_updated_config(
    old_cfg: dict | None,
    cam_meta: dict,
    mla_block: int,
    zoom_res: dict | None,
    focus_res: dict | None,
    zoom_sn: str,
    focus_sn: str,
) -> dict:
    old_cam = (old_cfg or {}).get("camera", {})
    old_zm = (old_cfg or {}).get("motors", {}).get("zoom", {})
    old_fc = (old_cfg or {}).get("motors", {}).get("focus", {})
    zoom_block = (
        {
            "type": old_zm.get("type", "EAFN"),
            "sn": zoom_sn,
            "fw": old_zm.get("fw", "3.8.1"),
            "direction_note": "increasing steps (+) moves 200mm -> 70mm (wide); decreasing (-) moves 70mm -> 200mm (tele)",
            **{k: v for k, v in zoom_res.items() if k != "z_mid_parked"},
        }
        if zoom_res is not None
        else dict(old_zm)
    )
    focus_block = (
        {
            "type": old_fc.get("type", "EAFN"),
            "sn": focus_sn,
            "fw": old_fc.get("fw", "3.8.1"),
            "direction_note": "decreasing steps (-) moves toward infinity; increasing (+) moves toward near MFD (~1.1m)",
            **focus_res,
        }
        if focus_res is not None
        else dict(old_fc)
    )
    return {
        "calibrated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "camera": {
            "model": cam_meta.get("model", old_cam.get("model", "MARS-6500-18GTM-TF")),
            "sn": cam_meta.get("sn", old_cam.get("sn", "")),
            "ip": "192.168.102.12" if cam_meta.get("sn") == "CFR24070002" else old_cam.get("ip", "192.168.102.11"),
            "nic_ip": old_cam.get("nic_ip", "192.168.102.1"),
            "mla_pitch_px": 12.96 if mla_block == 13 else 9.022,
            "mla_block_p": int(mla_block),
        },
        "motors": {
            "zoom": zoom_block,
            "focus": focus_block,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Autonomous optical calibration of dual EAFN zoom/focus limits")
    parser.add_argument("--cfg", type=str, default=str(DEFAULT_CFG_PATH), help="Path to rig_devices.json")
    parser.add_argument("--dll", type=str, default=str(DEFAULT_DLL_PATH), help="Path to EAF_focuser.dll")
    parser.add_argument("--zoom-sn", type=str, default="", help="Override zoom EAFN serial number")
    parser.add_argument("--focus-sn", type=str, default="", help="Override focus EAFN serial number")
    parser.add_argument("--mla-block", type=int, default=13, choices=[9, 13], help="MLA macro-block size (13 or 9)")
    parser.add_argument("--sn", "--camera-sn", dest="camera_sn", type=str, default="", help="Override MARS-6500 serial number")
    parser.add_argument("--exp-ms", type=float, default=None, help="Fixed exposure in ms (omit for auto-expose)")
    parser.add_argument("--focus-only", action="store_true", help="Calibrate focus axis only (preserve zoom config)")
    parser.add_argument("--zoom-only", action="store_true", help="Calibrate zoom axis only (preserve focus config)")
    parser.add_argument("--write", action="store_true", help="Write updated limits atomically to --cfg")
    parser.add_argument("--report", type=str, default="", help="Optional path to save full JSON calibration report")
    parser.add_argument("--mock", action="store_true", help="Run offline test against synthetic lens/motors")
    args = parser.parse_args()
    if args.focus_only and args.zoom_only:
        raise SystemExit("Cannot combine --focus-only and --zoom-only")

    cfg_path = pathlib.Path(args.cfg)
    old_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else None
    zoom_sn = args.zoom_sn or ((old_cfg or {}).get("motors", {}).get("zoom", {}).get("sn") or DEFAULT_ZOOM_SN)
    focus_sn = args.focus_sn or ((old_cfg or {}).get("motors", {}).get("focus", {}).get("sn") or DEFAULT_FOCUS_SN)
    camera_sn = resolve_mars_serial(serial=args.camera_sn, mla_block=args.mla_block, rig_cfg=old_cfg)

    hw = MockRigHardware() if args.mock else RealRigHardware(
        zoom_sn=zoom_sn,
        focus_sn=focus_sn,
        mla_block=args.mla_block,
        exp_ms=args.exp_ms,
        dll_path=pathlib.Path(args.dll),
        serial=camera_sn,
    )
    try:
        z_center = ensure_centered_counter(hw, "zoom") if not args.focus_only else {"skipped": True}
        f_center = ensure_centered_counter(hw, "focus") if not args.zoom_only else {"skipped": True}

        static_mad = 999.0
        for attempt in range(5):
            frames = [hw.grab_macro() for _ in range(4)]
            static_mad = float(np.median([robust_mad(frames[i], frames[i + 1]) for i in range(3)]))
            if static_mad <= 6.0:
                break
            print(f"  [wait] startup static_MAD={static_mad:.2f} DN > 6.0 (transient motion?), retry {attempt+1}/5...")
            time.sleep(2.0)
        print(f"Camera: {hw.cam_meta} | static_MAD(robust)={static_mad:.3f} DN")

        zoom_res = None if args.focus_only else calibrate_zoom(hw, static_mad=static_mad)
        focus_res = None if args.zoom_only else calibrate_focus(hw, static_mad=static_mad)

        new_cfg = build_updated_config(old_cfg, hw.cam_meta, args.mla_block, zoom_res, focus_res, zoom_sn, focus_sn)
        print("\n================ CALIBRATED RIG CONFIG ================")
        print(json.dumps(new_cfg, indent=2, ensure_ascii=False))

        gate_errors: list[str] = []
        if zoom_res is not None:
            if zoom_res["verified_full_range_slip_steps"] > 3.0:
                gate_errors.append(f"zoom full-range slip {zoom_res['verified_full_range_slip_steps']} > 3.0 steps")
            if not (2800 <= zoom_res["physical_span_steps"] <= 3800):
                gate_errors.append(f"zoom physical_span {zoom_res['physical_span_steps']} outside [2800, 3800]")
        if focus_res is not None:
            if focus_res["verified_full_range_ten_err_pct"] > 3.0:
                gate_errors.append(f"focus full-range ten_err {focus_res['verified_full_range_ten_err_pct']}% > 3.0%")
            if not (5200 <= focus_res["physical_span_steps"] <= 6200):
                gate_errors.append(f"focus physical_span {focus_res['physical_span_steps']} outside [5200, 6200]")

        if args.report:
            rp = pathlib.Path(args.report)
            write_json_atomic(
                rp,
                {
                    "counter_reset": {"zoom": z_center, "focus": f_center},
                    "static_mad_dn": round(static_mad, 4),
                    "gate_passed": len(gate_errors) == 0,
                    "gate_errors": gate_errors,
                    "config": new_cfg,
                },
                allow_nan=False,
                indent=2,
            )
            print(f"Saved report to {rp}")

        if gate_errors:
            print("VERIFICATION GATE FAILED (refusing to overwrite rig_devices.json):")
            for ge in gate_errors:
                print(f"  - {ge}")
            return 2

        if args.write:
            if cfg_path.exists():
                bak = cfg_path.with_name(cfg_path.stem + "_bak_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".json")
                bak.write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
                print(f"Backed up old config to {bak}")
            write_json_atomic(cfg_path, new_cfg, allow_nan=False, indent=2)
            print(f"Updated {cfg_path}")
        else:
            print("(Dry run: pass --write to update rig_devices.json)")
    finally:
        hw.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
