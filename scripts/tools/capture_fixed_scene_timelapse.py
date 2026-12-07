"""Fixed-scene RAW time-lapse on a Daheng MARS-6500: periodic full-frame bursts + temperature log.

For watching drift of a scene that does not move (fixed targets, tripod untouched). The camera streams
continuously (same heat load as live capture); every --period-s a burst of --burst consecutive full
frames is written as uncompressed 16-bit TIFF, and sensor temperature / TEC target are logged every
second. The script does not write any camera feature except exposure / Mono12 setup; in particular it
never changes the TEC target, it only records it.

Stop it by creating a file named STOP in --out-dir (clean stream-off and close), or after --max-min.

Outputs: burst_NNNN_fK.tif, timelapse_log.csv (one row per second), bursts.csv (one row per frame),
quicklook_NNNN.jpg for the first burst and every --quicklook-every-th one (integer-sampled centre
pixels: a rough picture only, not for measurement), capture_note.txt.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import pathlib
import sys
import time

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent.parent, pathlib.Path(r"C:\Users\Thinkpad\lidar_tools")):
    if (_cand / "lf_common").is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from lf_common.camera import DahengCameraBackend, MockCameraBackend, configure_mars_mono12  # noqa: E402


def now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="milliseconds")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--serial", default="CFR24070002")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--period-s", type=float, default=60.0)
    ap.add_argument("--burst", type=int, default=5)
    ap.add_argument("--exp-ms", type=float, default=30.0)
    ap.add_argument("--max-min", type=float, default=240.0)
    ap.add_argument("--pitch-px", type=int, default=9, help="micro-lens pitch for the quicklook decimation")
    ap.add_argument("--quicklook-every", type=int, default=10)
    ap.add_argument("--roi", action="append", default=[], metavar="NAME:Y0:Y1:X0:X1",
                    help="raw-pixel box to save per burst as burst_NNNN_NAME.npz (roi_u16, roi_raw_box, t_frames_unix) "
                         "instead of full-frame TIFFs; repeatable")
    ap.add_argument("--full-every", type=int, default=10, help="with --roi: also save one full frame every N bursts (0 = never)")
    ap.add_argument("--motor-every-s", type=float, default=0.0, help="log EAF motor position/temperature (read-only) every N s; 0 = off")
    ap.add_argument("--note", default="")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    import tifffile

    rois = []
    for spec in args.roi:
        nm, y0, y1, x0, x1 = spec.split(":")
        rois.append((nm, int(y0), int(y1), int(x0), int(x1)))
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stop_file = out / "STOP"
    if stop_file.exists():
        stop_file.unlink()

    cam = MockCameraBackend(devices=[{"index": 1, "sn": args.serial, "model_name": "MOCK"}]) if args.mock else DahengCameraBackend()
    info = cam.open(serial=args.serial, allow_index_fallback=False, force_ip=None)
    t_first = cam.read_temps()
    print(f"[{now_iso()}] opened {info.get('sn')} {info.get('ip')}; temps {t_first}", flush=True)
    configure_mars_mono12(cam, exp_ms=args.exp_ms)
    cam.set_trigger_mode("continuous")
    (out / "capture_note.txt").write_text(
        "Fixed-scene RAW time-lapse (capture_fixed_scene_timelapse.py)\n"
        f"start: {now_iso()}\ncamera: {args.serial}\n"
        f"exposure: {args.exp_ms} ms, Mono12, BlackLevel 80, Gain 0 dB\n"
        f"TEC at start: enable={t_first.get('tec_enable')} target={t_first.get('tec_target_c')} C sensor={t_first.get('sensor_temp_c')} C (not changed by this script)\n"
        f"burst: {args.burst} frames every {args.period_s} s\n"
        "aperture: Nikon 70-200E locked wide open F2.8; lens, MLA, tripod not touched\n"
        f"power-on duration / ambient / scene: {args.note or 'NOT RECORDED'}\n", encoding="utf-8")

    flog = (out / "timelapse_log.csv").open("w", newline="", encoding="utf-8")
    wlog = csv.writer(flog)
    wlog.writerow(["t_iso", "t_rel_s", "sensor_temp_c", "tec_target_c", "tec_enable", "fps", "center_mean_adu"])
    fb = (out / "bursts.csv").open("w", newline="", encoding="utf-8")
    wb = csv.writer(fb)
    wb.writerow(["burst", "frame", "file", "t_iso", "t_rel_s", "frame_id", "sensor_temp_c", "max_adu", "n_ge_4090", "center_mean_adu"])

    fm = wm = None
    read_motors = None
    if args.motor_every_s > 0:
        try:
            from lf_common.rig import read_motors_readonly as read_motors
            fm = (out / "motors_log.csv").open("w", newline="", encoding="utf-8")
            wm = csv.writer(fm)
            wm.writerow(["t_iso", "t_rel_s", "ok", "motors_json"])
        except Exception as exc:
            print(f"motor logging unavailable: {exc!r}", flush=True)
            read_motors = None
    import json as _json
    burst_crops: dict = {}
    burst_ts: list = []
    next_motor = time.monotonic()
    with (out / "capture_note.txt").open("a", encoding="utf-8") as _f:
        _f.write(f"rois (raw px, name:y0:y1:x0:x1): {args.roi or 'none, full frames'}; full frame every {args.full_every} bursts; motor log every {args.motor_every_s} s" + chr(10))
    cam.stream_on()
    t0 = time.monotonic()
    next_burst, next_log, burst_idx, in_burst = t0 + 5.0, t0, 0, 0
    n_since, t_fps, last_mean, last_temp = 0, t0, None, t_first.get("sensor_temp_c")
    status = "max_min_reached"
    try:
        while time.monotonic() - t0 < args.max_min * 60.0:
            if stop_file.exists():
                status = "stop_file"
                break
            fr = cam.get_image(timeout_ms=3000)
            now = time.monotonic()
            good = fr.data is not None and not fr.is_timeout and not fr.is_incomplete
            if good:
                n_since += 1
                h, w = fr.data.shape[:2]
                last_mean = float(fr.data[h // 2 - 100:h // 2 + 100, w // 2 - 100:w // 2 + 100].mean())
                if in_burst == 0 and now >= next_burst:
                    in_burst = args.burst
                    next_burst += args.period_s
                    if next_burst < now:
                        next_burst = now + args.period_s
                if in_burst > 0:
                    k = args.burst - in_burst
                    arr = np.ascontiguousarray(fr.data)
                    name = f"burst_{burst_idx:04d}_f{k}.tif"
                    if rois:
                        if k == 0:
                            burst_crops, burst_ts = {nm: [] for nm, *_ in rois}, []
                        for nm, y0, y1, x0, x1 in rois:
                            burst_crops[nm].append(arr[y0:y1, x0:x1].copy())
                        burst_ts.append(time.time())
                        save_full = args.full_every > 0 and k == 0 and burst_idx % args.full_every == 0
                        if not save_full:
                            name = ""
                        if in_burst == 1:  # last frame of the burst: flush crops
                            for nm, y0, y1, x0, x1 in rois:
                                pn = out / f"burst_{burst_idx:04d}_{nm}.npz"
                                tmpn = out / f"burst_{burst_idx:04d}_{nm}.tmp.npz"
                                np.savez(str(tmpn), roi_u16=np.stack(burst_crops[nm]), roi_raw_box=np.array([y0, y1, x0, x1]),
                                         t_frames_unix=np.array(burst_ts))
                                tmpn.replace(pn)
                    else:
                        save_full = True
                    if save_full:
                        tifffile.imwrite(str(out / (name + ".tmp")), arr)
                        (out / (name + ".tmp")).replace(out / name)
                    wb.writerow([burst_idx, k, name, now_iso(), round(now - t0, 2), fr.frame_id, last_temp,
                                 int(arr.max()), int((arr >= 4090).sum()), round(last_mean, 2)])
                    fb.flush()
                    if k == 0 and burst_idx % max(1, args.quicklook_every) == 0:
                        try:
                            import cv2
                            p = args.pitch_px
                            q = arr[p // 2::p, p // 2::p].astype(np.float32)
                            q = np.clip(q / max(float(np.percentile(q, 99.8)), 1.0) * 255.0, 0, 255).astype(np.uint8)
                            cv2.imwrite(str(out / f"quicklook_{burst_idx:04d}.jpg"), q, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        except Exception as exc:  # quicklook is best-effort
                            print(f"quicklook failed: {exc!r}", flush=True)
                    in_burst -= 1
                    if in_burst == 0:
                        print(f"[{now_iso()}] burst {burst_idx} saved; T={last_temp} C; centre mean {last_mean:.0f} ADU", flush=True)
                        burst_idx += 1
            if read_motors is not None and now >= next_motor:
                next_motor = now + args.motor_every_s
                try:
                    mres = read_motors()
                    wm.writerow([now_iso(), round(now - t0, 1), mres.get("ok"), _json.dumps(mres.get("motors"), default=str)])
                    fm.flush()
                except Exception as exc:
                    wm.writerow([now_iso(), round(now - t0, 1), False, repr(exc)])
            if now >= next_log:
                temps = cam.read_temps()
                last_temp = temps.get("sensor_temp_c")
                wlog.writerow([now_iso(), round(now - t0, 2), last_temp, temps.get("tec_target_c"), temps.get("tec_enable"),
                               round(n_since / max(now - t_fps, 1e-6), 2), None if last_mean is None else round(last_mean, 2)])
                flog.flush()
                n_since, t_fps = 0, now
                next_log = max(next_log + 1.0, now)
    except KeyboardInterrupt:
        status = "interrupted"
    finally:
        try:
            cam.stream_off()
        finally:
            cam.close()
            flog.close()
            fb.close()
            if fm is not None:
                fm.close()
    with (out / "capture_note.txt").open("a", encoding="utf-8") as f:
        f.write(f"end: {now_iso()}  status: {status}  bursts: {burst_idx}\n")
    print(f"[{now_iso()}] finished: {status}; {burst_idx} bursts", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
