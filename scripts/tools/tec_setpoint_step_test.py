"""TEC setpoint step test for a Daheng MARS-6500: can the sensor hold a given target temperature?

Sequence (camera streaming continuously the whole time, as in real capture):
    baseline at the setpoint found on the camera  ->  each requested setpoint, held for --hold-min,
    with one stream-off/stream-on load step in the middle  ->  restore the original setpoint.

The original TEC target and enable state are read first and restored in a ``finally`` block, also
on Ctrl-C or error. Nothing else on the camera is changed except exposure / Mono12 setup
(skip with --no-configure). No calibration file is touched.

Outputs in --out-dir: ``tec_step_log.csv`` (one row per sample), ``tec_step_summary.json`` (per-segment
hold verdict), ``capture_note.txt`` and, with --save-frames, one full-frame TIFF at the end of each
segment (for micro-image width / white-field comparison).

Hold verdict per segment ("measured", not "why"):
    reach_s            first time |T_sensor - target| <= --tol-c, seconds from the setpoint write
    tail_*             statistics of T_sensor over the last --tail-min minutes
    tail_within_tol    fraction of tail samples within --tol-c of the target
    tail_slope_c_per_min   least-squares slope over the tail
    load_step_recover_s    time after stream-on until back within --tol-c
    holds              reach_s is not None and tail_within_tol >= 0.95 and |slope| <= --max-slope

Hardware-untested as of 2026-12-07 (validated with --mock only); the first real run is the test of
whether TecTargetTemperature is writable under a control handle at all.

Example (P16Gen2, camera free, i.e. no viewer holding it):
    python tec_setpoint_step_test.py --serial CFR24070002 --setpoints 10,15 --out-dir D:\\20261208_m9_tec_step
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent.parent, pathlib.Path(r"C:\Users\Thinkpad\lidar_tools")):
    if (_cand / "lf_common").is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from lf_common.camera import DahengCameraBackend, MockCameraBackend, configure_mars_mono12  # noqa: E402

SAFE_SETPOINT_RANGE_C = (-5.0, 25.0)
ABORT_SENSOR_TEMP_C = 45.0
READBACK_TOL_C = 0.05


class _ThermalMock(MockCameraBackend):
    """Mock with a first-order sensor temperature response, for dry runs without hardware.

    floor_c models a saturated TEC (cannot cool below it); ceil_c models a cool-only TEC in a cold
    room (cannot go above ambient + self-heating)."""

    def __init__(self, *, tau_s: float = 4.0, floor_c: float = 1.5, ceil_c: float = 30.0, start_c: float = 1.5, **kw: Any):
        super().__init__(**kw)
        self._sim_t = float(start_c)
        self._sim_last = time.monotonic()
        self._sim_tau = float(tau_s)
        self._sim_floor = float(floor_c)
        self._sim_ceil = float(ceil_c)
        self._sim_target = 0.0
        self._sim_enable = True
        self._sim_streaming = False

    def stream_on(self) -> None:
        super().stream_on()
        self._sim_streaming = True

    def stream_off(self) -> None:
        super().stream_off()
        self._sim_streaming = False

    def set_tec(self, enable: bool, target_c: float = 0.0) -> tuple[bool, str]:
        self._sim_enable, self._sim_target = bool(enable), float(target_c)
        return True, ""

    def read_temps(self) -> dict[str, Any]:
        now = time.monotonic()
        dt, self._sim_last = now - self._sim_last, now
        floor = self._sim_floor - (0.0 if self._sim_streaming else 0.6)  # less heat load when idle
        goal = min(max(self._sim_target, floor), self._sim_ceil)
        self._sim_t += (goal - self._sim_t) * (1.0 - np.exp(-dt / self._sim_tau))
        t = round(self._sim_t, 1)
        return {"sensor_temp_c": t, "mainboard_temp_c": None, "temperatures": {"Sensor": t},
                "tec_enable": self._sim_enable, "tec_target_c": self._sim_target, "fan_enable": True}


def now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def try_feature(cam: Any, name: str) -> Any:
    try:
        if cam.is_implemented(name):
            v = cam.get_feature(name)
            return v[0] if isinstance(v, tuple) else v
    except Exception:
        return None
    return None


def write_and_verify_tec(cam: Any, enable: bool, target_c: float) -> tuple[bool, str, float | None]:
    ok, msg = cam.set_tec(bool(enable), float(target_c))
    rb = cam.read_temps().get("tec_target_c")
    if not ok:
        return False, msg or "set_tec returned False", rb
    if rb is None:
        return False, "target not readable after write", rb
    if abs(float(rb) - float(target_c)) > READBACK_TOL_C:
        return False, f"readback {rb} != requested {target_c} (node not writable under this handle?)", float(rb)
    return True, "", float(rb)


def segment_verdict(rows: list[dict[str, Any]], target: float, t_write: float, args: argparse.Namespace) -> dict[str, Any]:
    t = np.array([r["t_rel_s"] for r in rows], dtype=float)
    temp = np.array([np.nan if r["sensor_temp_c"] is None else r["sensor_temp_c"] for r in rows], dtype=float)
    streaming = np.array([bool(r["streaming"]) for r in rows])
    out: dict[str, Any] = {"target_c": target, "n_samples": int(len(rows)), "duration_s": round(float(t[-1] - t[0]), 1) if len(t) else 0.0}
    ok = np.isfinite(temp)
    if ok.sum() < 5:
        out.update({"holds": False, "reason": "too few temperature samples"})
        return out
    within = np.abs(temp - target) <= args.tol_c
    idx = np.where(within & ok)[0]
    out["reach_s"] = round(float(t[idx[0]] - t_write), 1) if len(idx) else None
    out["start_c"] = float(temp[ok][0])
    out["end_c"] = float(temp[ok][-1])
    tail = ok & (t >= t[-1] - args.tail_min * 60.0) & streaming
    if tail.sum() >= 5:
        tt, tv = t[tail] / 60.0, temp[tail]
        slope = float(np.polyfit(tt, tv, 1)[0]) if np.ptp(tt) > 0 else 0.0
        out.update({
            "tail_n": int(tail.sum()),
            "tail_mean_c": round(float(tv.mean()), 3), "tail_min_c": float(tv.min()), "tail_max_c": float(tv.max()),
            "tail_within_tol": round(float(np.mean(np.abs(tv - target) <= args.tol_c)), 3),
            "tail_slope_c_per_min": round(slope, 4),
        })
    # load step: last stream-off -> stream-on transition inside the segment
    on_edges = [i for i in range(1, len(rows)) if streaming[i] and not streaming[i - 1]]
    if on_edges:
        i0 = on_edges[-1]
        off_start = max(j for j in range(i0) if streaming[j]) if streaming[:i0].any() else 0
        dip = temp[off_start:i0]
        after = np.where(within[i0:] & ok[i0:])[0]
        out["load_step_idle_min_c"] = float(np.nanmin(dip)) if np.isfinite(dip).any() else None
        out["load_step_idle_max_c"] = float(np.nanmax(dip)) if np.isfinite(dip).any() else None
        out["load_step_peak_after_on_c"] = float(np.nanmax(temp[i0:i0 + max(5, int(180 / args.sample_s))]))
        out["load_step_recover_s"] = round(float(t[i0 + after[0]] - t[i0]), 1) if len(after) else None
    out["holds"] = bool(out.get("reach_s") is not None and out.get("tail_within_tol", 0.0) >= 0.95
                        and abs(out.get("tail_slope_c_per_min", 9.9)) <= args.max_slope)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--serial", default="CFR24070002", help="camera serial; refuses to run on any other device")
    ap.add_argument("--setpoints", default="10,15", help="comma-separated TEC targets in deg C, tested in order")
    ap.add_argument("--baseline-min", type=float, default=10.0)
    ap.add_argument("--hold-min", type=float, default=25.0)
    ap.add_argument("--tail-min", type=float, default=15.0, help="tail window used for the hold verdict")
    ap.add_argument("--load-step-s", type=float, default=120.0, help="stream-off duration in the middle of each hold; 0 disables")
    ap.add_argument("--restore-min", type=float, default=10.0, help="how long to log after restoring the original setpoint")
    ap.add_argument("--sample-s", type=float, default=1.0)
    ap.add_argument("--tol-c", type=float, default=0.15, help="display resolution is 0.1 C")
    ap.add_argument("--max-slope", type=float, default=0.01, help="max |tail slope| in C/min to call it holding")
    ap.add_argument("--exp-ms", type=float, default=30.0)
    ap.add_argument("--no-configure", action="store_true", help="do not touch exposure / pixel format")
    ap.add_argument("--save-frames", action="store_true", help="save one full-frame TIFF at the end of each segment (130 MB each)")
    ap.add_argument("--allow-wide", action="store_true", help=f"allow setpoints outside {SAFE_SETPOINT_RANGE_C}")
    ap.add_argument("--restore-target-c", type=float, default=None,
                    help="restore to this target instead of the one found on the camera (use when resuming after a killed run)")
    ap.add_argument("--note", default="", help="free text for capture_note.txt (ambient temperature, scene, power-on time)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mock", action="store_true", help="dry run with a simulated camera")
    ap.add_argument("--mock-floor-c", type=float, default=1.5)
    ap.add_argument("--mock-ceil-c", type=float, default=30.0)
    args = ap.parse_args()

    setpoints = [float(s) for s in args.setpoints.split(",") if s.strip()]
    for sp in setpoints:
        if not args.allow_wide and not (SAFE_SETPOINT_RANGE_C[0] <= sp <= SAFE_SETPOINT_RANGE_C[1]):
            ap.error(f"setpoint {sp} outside {SAFE_SETPOINT_RANGE_C}; pass --allow-wide to override")
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mock:
        cam: Any = _ThermalMock(devices=[{"index": 1, "sn": args.serial, "model_name": "MARS-6500 (MOCK)"}],
                                floor_c=args.mock_floor_c, ceil_c=args.mock_ceil_c, start_c=args.mock_floor_c)
    else:
        cam = DahengCameraBackend()
    info = cam.open(serial=args.serial, allow_index_fallback=False, force_ip=None)
    sn = try_feature(cam, "DeviceSerialNumber")
    if sn is not None and str(sn) != args.serial:
        cam.close()
        raise SystemExit(f"opened {sn}, expected {args.serial}; aborting before any write")

    t0_temps = cam.read_temps()
    orig_target, orig_enable = t0_temps.get("tec_target_c"), t0_temps.get("tec_enable")
    if orig_target is None or orig_enable is None:
        cam.close()
        raise SystemExit(f"cannot read original TEC state ({t0_temps}); refusing to write without a value to restore")
    rng = None
    try:
        rng = cam.get_feature_range("TecTargetTemperature")
    except Exception:
        pass
    if isinstance(rng, dict) and rng.get("min") is not None and rng.get("max") is not None:
        for sp in setpoints:
            if not (float(rng["min"]) <= sp <= float(rng["max"])):
                cam.close()
                raise SystemExit(f"setpoint {sp} outside node range {rng}")
    found_target = orig_target
    if args.restore_target_c is not None:
        orig_target = float(args.restore_target_c)
    print(f"[{now_iso()}] opened {info}; original TEC enable={orig_enable} target={orig_target} C; sensor={t0_temps.get('sensor_temp_c')} C")

    cfg = None
    if not args.no_configure:
        cfg = configure_mars_mono12(cam, exp_ms=args.exp_ms)
    cam.set_trigger_mode("continuous")

    rows: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    state = {"streaming": False, "n_frames": 0, "last_mean": None, "t_start": time.monotonic()}
    csv_path = out_dir / "tec_step_log.csv"
    fields = ["t_iso", "t_rel_s", "segment", "target_requested_c", "target_readback_c", "sensor_temp_c", "mainboard_temp_c",
              "tec_enable", "fan_enable", "fan_speed_rpm", "streaming", "fps", "center_mean_adu"]
    fcsv = csv_path.open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(fcsv, fieldnames=fields)
    writer.writeheader()

    def stream(on: bool) -> None:
        if on and not state["streaming"]:
            cam.stream_on()
        elif not on and state["streaming"]:
            cam.stream_off()
        state["streaming"] = on
        events.append({"t_iso": now_iso(), "t_rel_s": round(time.monotonic() - state["t_start"], 1), "event": "stream_on" if on else "stream_off"})

    def run_segment(name: str, target: float, minutes: float, load_step: bool, t_write: float) -> list[dict[str, Any]]:
        seg_rows: list[dict[str, Any]] = []
        t_seg0 = time.monotonic()
        t_end = t_seg0 + minutes * 60.0
        step_at = t_seg0 + minutes * 30.0 if (load_step and args.load_step_s > 0 and minutes * 60.0 > 3 * args.load_step_s) else None
        step_until = None
        next_sample, n_since, t_fps = t_seg0, 0, t_seg0
        last_frame = None
        while time.monotonic() < t_end:
            now = time.monotonic()
            if step_at is not None and step_until is None and now >= step_at:
                stream(False)
                step_until = now + args.load_step_s
            if step_until is not None and step_until > 0 and now >= step_until:
                stream(True)
                step_until = -1.0
            if state["streaming"]:
                fr = cam.get_image(timeout_ms=2000)
                if fr.data is not None and not fr.is_timeout and not fr.is_incomplete:
                    n_since += 1
                    state["n_frames"] += 1
                    h, w = fr.data.shape[:2]
                    state["last_mean"] = float(fr.data[h // 2 - 100:h // 2 + 100, w // 2 - 100:w // 2 + 100].mean())
                    last_frame = fr.data
            else:
                time.sleep(min(0.05, args.sample_s / 4))
            now = time.monotonic()
            if now >= next_sample:
                temps = cam.read_temps()
                fps = n_since / max(now - t_fps, 1e-6)
                n_since, t_fps = 0, now
                row = {
                    "t_iso": now_iso(), "t_rel_s": round(now - state["t_start"], 2), "segment": name,
                    "target_requested_c": target, "target_readback_c": temps.get("tec_target_c"),
                    "sensor_temp_c": temps.get("sensor_temp_c"), "mainboard_temp_c": temps.get("mainboard_temp_c"),
                    "tec_enable": temps.get("tec_enable"), "fan_enable": temps.get("fan_enable"),
                    "fan_speed_rpm": try_feature(cam, "FanSpeed"), "streaming": int(state["streaming"]),
                    "fps": round(fps, 2), "center_mean_adu": None if state["last_mean"] is None else round(state["last_mean"], 2),
                }
                writer.writerow(row)
                fcsv.flush()
                seg_rows.append(row)
                rows.append(row)
                if len(seg_rows) % max(1, int(30 / args.sample_s)) == 1:
                    print(f"[{row['t_iso']}] {name}: T={row['sensor_temp_c']} C target={row['target_readback_c']} C fps={row['fps']} stream={row['streaming']}")
                ts = temps.get("sensor_temp_c")
                if ts is not None and float(ts) > ABORT_SENSOR_TEMP_C:
                    raise RuntimeError(f"sensor at {ts} C > {ABORT_SENSOR_TEMP_C} C; aborting")
                next_sample = max(next_sample + args.sample_s, now)
        if step_until is not None and step_until > 0:  # segment ended while idle
            stream(True)
        if args.save_frames and last_frame is not None:
            import tifffile  # local import: only needed with --save-frames
            p = out_dir / f"frame_end_{name}.tif"
            tifffile.imwrite(str(p), np.ascontiguousarray(last_frame))
            events.append({"t_iso": now_iso(), "event": "saved_frame", "path": p.name})
        v = segment_verdict(seg_rows, target, t_write - state["t_start"], args)
        v["segment"] = name
        segments.append(v)
        print(f"    -> {json.dumps(v, ensure_ascii=False)}")
        return seg_rows

    status, error = "completed", ""
    restore = {"ok": None, "msg": "", "readback_c": None}
    try:
        stream(True)
        if args.baseline_min > 0:
            run_segment(f"baseline_{float(found_target):g}C", float(found_target), args.baseline_min, False, time.monotonic())
        for sp in setpoints:
            ok, msg, rb = write_and_verify_tec(cam, True, sp)
            events.append({"t_iso": now_iso(), "t_rel_s": round(time.monotonic() - state["t_start"], 1),
                           "event": "write_target", "requested_c": sp, "ok": ok, "msg": msg, "readback_c": rb})
            print(f"[{now_iso()}] write target {sp} C -> ok={ok} readback={rb} {msg}")
            if not ok:
                status, error = "write_failed", f"setpoint {sp}: {msg}"
                break
            run_segment(f"hold_{sp:g}C", sp, args.hold_min, True, time.monotonic())
    except KeyboardInterrupt:
        status, error = "interrupted", "KeyboardInterrupt"
    except Exception as exc:  # still restore below
        status, error = "error", repr(exc)
    finally:
        try:
            ok, msg, rb = write_and_verify_tec(cam, bool(orig_enable), float(orig_target))
            restore = {"ok": ok, "msg": msg, "readback_c": rb}
            print(f"[{now_iso()}] RESTORE TEC enable={orig_enable} target={orig_target} C -> ok={ok} readback={rb} {msg}")
            if ok and status == "completed" and args.restore_min > 0:
                try:
                    run_segment(f"restore_{orig_target:g}C", float(orig_target), args.restore_min, False, time.monotonic())
                except KeyboardInterrupt:
                    pass
        except Exception as exc:
            restore = {"ok": False, "msg": repr(exc), "readback_c": None}
        if not restore["ok"]:
            print("!" * 78 + f"\nTEC TARGET WAS NOT RESTORED TO {orig_target} C ({restore['msg']}). Fix by hand before any capture.\n" + "!" * 78)
        try:
            if state["streaming"]:
                cam.stream_off()
        finally:
            cam.close()
            fcsv.close()

    summary = {
        "created_at": now_iso(), "status": status, "error": error, "mock": bool(args.mock),
        "camera": {"serial": args.serial, "open_info": info, "configure": cfg if isinstance(cfg, dict) else None},
        "original": {"tec_enable": orig_enable, "tec_target_c": orig_target, "sensor_temp_c": t0_temps.get("sensor_temp_c")},
        "target_node_range": rng, "restore": restore, "segments": segments, "events": events,
        "args": {k: v for k, v in vars(args).items()}, "n_frames_grabbed": state["n_frames"],
    }
    (out_dir / "tec_step_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    (out_dir / "capture_note.txt").write_text(
        "TEC setpoint step test (tec_setpoint_step_test.py)\n"
        f"time: {summary['created_at']}\ncamera: {args.serial}  mock: {args.mock}\n"
        f"exposure: {args.exp_ms} ms, Mono12, BlackLevel 80, Gain 0 dB (configure skipped: {args.no_configure})\n"
        f"original TEC: enable={orig_enable} target={orig_target} C; restored ok: {restore['ok']} (readback {restore['readback_c']})\n"
        f"setpoints tested: {setpoints}; hold {args.hold_min} min each; load step {args.load_step_s} s stream-off\n"
        "aperture: Nikon 70-200E locked wide open F2.8; lens and MLA not touched by this script\n"
        f"camera power-on duration, ambient temperature, scene: {args.note or 'NOT RECORDED - fill in by hand'}\n",
        encoding="utf-8")
    print(f"[{now_iso()}] status={status} {error}; log: {csv_path}")
    for v in segments:
        print(f"  {v['segment']:>16}: holds={v.get('holds')} reach_s={v.get('reach_s')} tail_mean={v.get('tail_mean_c')} "
              f"within_tol={v.get('tail_within_tol')} slope={v.get('tail_slope_c_per_min')} recover_s={v.get('load_step_recover_s')}")
    return 0 if (status == "completed" and restore["ok"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
