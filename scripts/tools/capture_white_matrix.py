"""Automated 2D (zoom x focus) Mono12 white-field matrix capture for MARS-6500 + dual ZWO EAFN.

Uses calibrated DualRigController soft limits (11/30 brass-gear版) with strictly descending
zoom (36605 -> 33738) and descending focus (36950 -> 31900) sweeps so every station approaches
along the standard (-) overshoot direction without unnecessary backlash detours.

Modes:
  --preview-only : Inspect 76 mm widest FoV coverage, auto-pick zero-clipping exposure, check
                   5-frame flicker, and save upright + micro-image crop visual QA JPEG.
  --run          : Execute full 74-station (9 zooms x 8 focuses, 200mm dense 9 focuses, plus
                   end repeat anchor) capture, writing raw Mono12 uint16 TIFFs, summary JSON,
                   capture_note.txt, and post-capture 6-panel visual QA JPEG.
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if not (_HERE / "lf_common").is_dir():
    _REPO = _HERE.parent.parent
    if (_REPO / "lf_common").is_dir() and str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))

from lf_common.camera import (  # noqa: E402
    _select_device_from_list,
    configure_mars_mono12,
    load_gxipy,
    read_camera_temps as _read_camera_temps,
    resolve_mars_serial,
)
from lf_common.io import (  # noqa: E402
    compute_u16_histogram_stats,
    macro_upright as _macro_upright,
    write_capture_note,
    write_json_atomic,
    write_tiff_u16_atomic,
)
from lf_common.rig import DualRigController  # noqa: E402


def build_white_grid(rig: DualRigController, compact: bool = False) -> tuple[list[tuple[int, float]], list[int], list[int], tuple[int, int]]:
    """Build (zoom_stops, focus_std, focus_200, anchor_pair) dynamically from calibrated rig_devices.json."""
    zc = rig.cfg["motors"]["zoom"]
    fc = rig.cfg["motors"]["focus"]
    z_lo = int(zc["soft_min"])
    z_hi = int(zc.get("overshoot_safe_max", int(zc["soft_max"]) - 250))
    f_lo = int(fc["soft_min"])
    f_hi = int(fc["soft_max"])
    z_span = max(1, z_hi - z_lo)
    f_span = max(1, f_hi - f_lo)

    # Full 9 zooms from widest (overshoot_safe_max ~76mm) down to tele (soft_min ~195mm)
    full_fracs = [
        (1.000, 76.0),
        (0.875, 85.0),
        (0.750, 95.0),
        (0.625, 107.0),
        (0.500, 120.0),
        (0.375, 135.0),
        (0.250, 153.0),
        (0.125, 173.0),
        (0.000, 195.0),
    ]
    use_fracs = [full_fracs[1], full_fracs[4], full_fracs[6], full_fracs[8]] if compact else full_fracs
    zoom_stops = [(int(round(z_lo + frac * z_span)), f_nom) for frac, f_nom in use_fracs]

    # Match 13x13 focus offset distribution relative to infinity soft_min, scaled cleanly inside [f_lo, f_hi]
    def f_at(rel_off: int) -> int:
        return int(max(f_lo, min(f_hi, round(f_lo + rel_off * (f_span / 5050.0)))))

    focus_std = sorted({f_hi, f_at(3800), f_at(2550), f_at(1400), f_at(1020), f_at(750), f_at(470), f_lo}, reverse=True)
    focus_200 = sorted({f_hi, f_at(3800), f_at(2550), f_at(1400), f_at(1020), f_at(750), f_at(535), f_at(410), f_lo}, reverse=True)
    anchor_pair = (zoom_stops[0][0], f_at(1020))
    return zoom_stops, focus_std, focus_200, anchor_pair


def save_mono12_tiff(path: pathlib.Path, arr: np.ndarray) -> None:
    write_tiff_u16_atomic(path, arr, compute_sha256=False)


def read_camera_temps(cam) -> dict[str, Any]:
    return _read_camera_temps(cam)


def compute_mono12_stats(arr: np.ndarray, flip180: bool = True) -> dict[str, Any]:
    """Fast exact 65MP Mono12 statistics + upright corner vignetting ratios."""
    h, w = arr.shape
    st = compute_u16_histogram_stats(arr, sat_threshold=4095, clip_to_4095=True)

    ps = 500
    cy, cx = h // 2, w // 2
    ctr = float(arr[cy - ps // 2 : cy + ps // 2, cx - ps // 2 : cx + ps // 2].mean())
    if flip180:
        c_tl = float(arr[h - ps : h, w - ps : w].mean())
        c_tr = float(arr[h - ps : h, 0:ps].mean())
        c_bl = float(arr[0:ps, w - ps : w].mean())
        c_br = float(arr[0:ps, 0:ps].mean())
    else:
        c_tl = float(arr[0:ps, 0:ps].mean())
        c_tr = float(arr[0:ps, w - ps : w].mean())
        c_bl = float(arr[h - ps : h, 0:ps].mean())
        c_br = float(arr[h - ps : h, w - ps : w].mean())
    denom = max(ctr, 1.0)
    return {
        "mean": st["mean_adu"],
        "min": st["min_adu"],
        "p01": st["p01_adu"],
        "p50": st["p50_adu"],
        "p995": st["p995_adu"],
        "max": st["max_adu"],
        "sat_px": st["sat_cnt"],
        "zero_px": st["zero_cnt"],
        "ctr": round(ctr, 2),
        "corner_ratios_upright": {
            "TL": round(c_tl / denom, 3),
            "TR": round(c_tr / denom, 3),
            "BL": round(c_bl / denom, 3),
            "BR": round(c_br / denom, 3),
        },
    }


def macro_upright(arr: np.ndarray, p: int = 13, flip180: bool = True) -> np.ndarray:
    return _macro_upright(arr, p=p, flip180=flip180)


def make_preview_qa(arr: np.ndarray, stats: dict[str, Any], title: str, out_path: pathlib.Path, mla_block: int = 13, flip180: bool = True) -> None:
    """Create 2-panel QA JPEG: full upright illumination map (scaled 0..4095) + 5 raw MLA crops."""
    m_up = macro_upright(arr, p=mla_block, flip180=flip180)
    left_u8 = np.clip(m_up / 4095.0 * 255.0, 0, 255).astype(np.uint8)
    left_im = Image.fromarray(left_u8).resize((640, 480), Image.BILINEAR).convert("RGB")
    dr = ImageDraw.Draw(left_im)
    cr = stats["corner_ratios_upright"]
    dr.rectangle([0, 0, 640, 28], fill=(0, 0, 0))
    dr.text((8, 6), f"{title} | mean={stats['mean']:.0f} p99.5={stats['p995']} max={stats['max']} sat={stats['sat_px']}", fill=(255, 255, 0))
    dr.text((10, 36), f"TL {cr['TL']:.3f}", fill=(0, 255, 255))
    dr.text((545, 36), f"TR {cr['TR']:.3f}", fill=(0, 255, 255))
    dr.text((10, 456), f"BL {cr['BL']:.3f}", fill=(0, 255, 255))
    dr.text((545, 456), f"BR {cr['BR']:.3f}", fill=(0, 255, 255))
    dr.text((285, 232), f"CTR {stats['ctr']:.0f}", fill=(255, 180, 0))

    h, w = arr.shape
    raw_up = arr[::-1, ::-1] if flip180 else arr
    cw = 7 * mla_block  # 7x7 microlenses
    patches = [
        ("TL", raw_up[120 : 120 + cw, 120 : 120 + cw]),
        ("TR", raw_up[120 : 120 + cw, w - 120 - cw : w - 120]),
        ("CENTER", raw_up[h // 2 - cw // 2 : h // 2 + cw // 2 + 1, w // 2 - cw // 2 : w // 2 + cw // 2 + 1]),
        ("BL", raw_up[h - 120 - cw : h - 120, 120 : 120 + cw]),
        ("BR", raw_up[h - 120 - cw : h - 120, w - 120 - cw : w - 120]),
    ]
    right_im = Image.new("RGB", (480, 480), (18, 18, 22))
    dr_r = ImageDraw.Draw(right_im)
    dr_r.rectangle([0, 0, 480, 28], fill=(0, 0, 0))
    dr_r.text((8, 6), f"Raw {cw}x{cw} (7x7 {mla_block}x{mla_block} MLA) crops — upright", fill=(255, 255, 0))
    coords = [(18, 42), (254, 42), (136, 178), (18, 314), (254, 314)]
    box_s = 148
    for (lbl, patch), (px, py) in zip(patches, coords):
        lo, hi = float(patch.min()), float(patch.max())
        u8 = np.clip((patch - lo) / max(hi - lo, 1.0) * 255.0, 0, 255).astype(np.uint8)
        pim = Image.fromarray(u8).resize((box_s, box_s), Image.NEAREST).convert("RGB")
        right_im.paste(pim, (px, py))
        dr_r.rectangle([px, py, px + box_s, py + 18], fill=(0, 0, 0))
        dr_r.text((px + 4, py + 3), f"{lbl} [{int(lo)}..{int(hi)}]", fill=(0, 255, 180))

    canvas = Image.new("RGB", (640 + 480, 480))
    canvas.paste(left_im, (0, 0))
    canvas.paste(right_im, (640, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path), quality=92)


def make_post_qa_montage(tiles_data: list[tuple[np.ndarray, str]], out_path: pathlib.Path) -> None:
    canvas = Image.new("RGB", (480 * 3, 360 * 2), (15, 15, 18))
    for i, (m_up, label) in enumerate(tiles_data[:6]):
        u8 = np.clip(m_up / 4095.0 * 255.0, 0, 255).astype(np.uint8)
        im = Image.fromarray(u8).resize((480, 360), Image.BILINEAR).convert("RGB")
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, 480, 26], fill=(0, 0, 0))
        dr.text((8, 6), label, fill=(255, 255, 0))
        canvas.paste(im, ((i % 3) * 480, (i // 3) * 360))
    canvas.save(str(out_path), quality=90)


def open_mars6500(
    serial: str | None = None,
    *,
    mla_block: int | None = None,
    rig_cfg: dict[str, Any] | None = None,
    model_contains: str | None = "MARS",
    dm: Any | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    gx = load_gxipy()
    if dm is None:
        dm = gx.DeviceManager()
    if hasattr(dm, "update_all_device_list"):
        dev_num, dev_infos = dm.update_all_device_list(2000)
    else:
        dev_num, dev_infos = dm.update_device_list()
    if dev_num < 1 or not dev_infos:
        raise RuntimeError("No Daheng camera detected")
    target_sn = resolve_mars_serial(serial=serial, mla_block=mla_block, rig_cfg=rig_cfg)
    chosen = _select_device_from_list(
        list(dev_infos),
        serial=target_sn,
        model_contains=model_contains if not target_sn else None,
        allow_index_fallback=False,
    )
    sn = str(chosen.get("sn", "") or "").strip()
    if sn:
        cam = dm.open_device_by_sn(sn)
    else:
        cam = dm.open_device_by_index(int(chosen.get("index", 1)))
    meta = configure_mars_mono12(
        cam,
        exp_ms=20.0,
        black_level=80.0,
        gain_db=0.0,
        reverse_xy=False,
    )
    return dm, cam, {
        "model": meta["model"],
        "sn": meta["sn"] or sn,
        "width": meta["width"],
        "height": meta["height"],
        "pixel_format": meta["pixel_format"],
        "black_level": 80.0,
        "gain_db": 0.0,
        "reverse_xy": False,
    }


def grab_burst(cam, n_frames: int) -> list[np.ndarray]:
    gx = load_gxipy()
    frames: list[np.ndarray] = []
    cam.stream_on()
    try:
        for _ in range(n_frames):
            raw = cam.data_stream[0].get_image(timeout=5000)
            if raw is None or raw.get_status() != gx.GxFrameStatusList.SUCCESS:
                raise RuntimeError("Failed to grab frame from MARS-6500")
            frames.append(raw.get_numpy_array().copy())
    finally:
        cam.stream_off()
    return frames


def auto_tune_exposure(cam, target_p995: float = 2650.0) -> float:
    exp_us = 20000.0
    for _ in range(8):
        cam.ExposureTime.set(exp_us)
        arr = grab_burst(cam, 1)[0]
        st = compute_mono12_stats(arr)
        p995 = float(st["p995"])
        print(f"  [auto-exp] exp={exp_us/1000.0:.2f} ms -> mean={st['mean']:.1f}, p99.5={p995:.0f}, max={st['max']}, sat={st['sat_px']}")
        if 2350.0 <= p995 <= 2950.0 and st["sat_px"] == 0 and st["max"] < 3700:
            break
        if p995 >= 4090:
            exp_us = max(200.0, exp_us * 0.45)
        else:
            ratio = (target_p995 - 80.0) / max(p995 - 80.0, 40.0)
            ratio = max(0.25, min(4.0, ratio))
            exp_us = max(200.0, min(200000.0, exp_us * ratio))
    # Round cleanly to 0.5 ms (or 1 ms if >= 10 ms)
    exp_ms = float(cam.ExposureTime.get()) / 1000.0
    if exp_ms >= 10.0:
        exp_ms = round(exp_ms)
    else:
        exp_ms = round(exp_ms * 2.0) / 2.0
    cam.ExposureTime.set(exp_ms * 1000.0)
    return float(cam.ExposureTime.get()) / 1000.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture 2D (9x8 or compact 4x8) white-field matrix on MARS-6500 + dual EAFN")
    parser.add_argument("--preview-only", action="store_true", help="Inspect widest & 200mm coverage, auto-expose, and save visual QA")
    parser.add_argument("--run", action="store_true", help="Execute 2D white-field matrix capture")
    parser.add_argument("--compact", action="store_true", help="Capture 4 working zooms (85/120/153/195mm) x 8 focuses (~4.5 min) instead of full 9x8")
    parser.add_argument("--mla-block", type=int, default=13, choices=[9, 13], help="MLA pitch block size (13 or 9)")
    parser.add_argument("--sn", "--camera-sn", dest="camera_sn", type=str, default="", help="Override MARS-6500 serial number")
    parser.add_argument("--no-flip180", action="store_true", help="Camera is mounted 0-deg upright (e.g. 9x9 CFR24070002)")
    parser.add_argument("--exp-ms", type=float, default=None, help="Fixed exposure in ms (omit to auto-tune at widest inf)")
    parser.add_argument("--out-dir", type=str, default="", help="Output directory on P16Gen2 D:")
    parser.add_argument("--preview-jpg", type=str, default=r"C:\Users\Thinkpad\zwo_eaf_sdk\preview_white_wide_qa.jpg")
    args = parser.parse_args()
    if not args.preview_only and not args.run:
        parser.error("Specify either --preview-only or --run")

    flip180 = not args.no_flip180
    rig = DualRigController()
    zoom_stops, focus_std, focus_200, anchor_pair = build_white_grid(rig, compact=args.compact)
    z_wide = zoom_stops[0][0]
    z_tele = zoom_stops[-1][0]
    f_inf = focus_std[-1]
    f_near = focus_std[0]

    target_sn = resolve_mars_serial(serial=args.camera_sn, mla_block=args.mla_block, rig_cfg=rig.cfg)
    dm, cam, cam_meta = open_mars6500(serial=target_sn, mla_block=args.mla_block, rig_cfg=rig.cfg)
    try:
        temps0 = read_camera_temps(cam)
        print(f"Camera: {cam_meta['model']} SN={cam_meta['sn']} | mla={args.mla_block}x{args.mla_block} flip180={flip180} | temps={temps0}")
        print(f"Rig initial status: {rig.status()}")
        print(f"Grid: zooms={zoom_stops} | f_std={focus_std} | f_200={focus_200} | anchor={anchor_pair}")

        if args.preview_only:
            pz, ez = rig.move_safe("zoom", z_wide)
            pf, ef = rig.move_safe("focus", f_inf)
            print(f"Preview position: zoom={pz} ({ez}), focus={pf} ({ef})")
            if args.exp_ms is None:
                exp_ms = auto_tune_exposure(cam)
            else:
                cam.ExposureTime.set(args.exp_ms * 1000.0)
                exp_ms = float(cam.ExposureTime.get()) / 1000.0
            burst = grab_burst(cam, 5)
            means = [float(f.mean()) for f in burst]
            flicker_pct = 100.0 * (max(means) - min(means)) / max(np.mean(means), 1.0)
            st_wide = compute_mono12_stats(burst[0], flip180=flip180)
            print(f"Wide ({z_wide}, {f_inf}) @ {exp_ms:.2f} ms | flicker={flicker_pct:.3f}% | stats={json.dumps(st_wide)}")
            make_preview_qa(
                burst[0], st_wide, f"Wide z={z_wide} f={f_inf} exp={exp_ms:.1f}ms",
                pathlib.Path(args.preview_jpg), mla_block=args.mla_block, flip180=flip180,
            )
            print(f"Saved preview QA JPEG: {args.preview_jpg}")

            pz2, ez2 = rig.move_safe("zoom", z_tele)
            f_tele = grab_burst(cam, 1)[0]
            st_tele = compute_mono12_stats(f_tele, flip180=flip180)
            print(f"Tele ({z_tele}, {f_inf}) @ {exp_ms:.2f} ms | stats={json.dumps(st_tele)}")
            pf2, ef2 = rig.move_safe("focus", f_near)
            f_near_arr = grab_burst(cam, 1)[0]
            st_near = compute_mono12_stats(f_near_arr, flip180=flip180)
            print(f"Tele near ({z_tele}, {f_near}) @ {exp_ms:.2f} ms | stats={json.dumps(st_near)}")
            return 0

        t_start = time.time()
        day_str = datetime.datetime.now().strftime("%Y%m%d")
        ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        tag_grid = "4x8" if args.compact else "9x8"
        out_dir = pathlib.Path(args.out_dir) if args.out_dir else pathlib.Path(rf"D:\{day_str}_white_matrix_{tag_grid}_{args.mla_block}x{args.mla_block}_{ts_str}_{cam_meta['sn']}")
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Output directory: {out_dir}")

        if args.exp_ms is None:
            rig.move_safe("zoom", z_wide)
            rig.move_safe("focus", f_inf)
            exp_ms = auto_tune_exposure(cam)
        else:
            cam.ExposureTime.set(args.exp_ms * 1000.0)
            exp_ms = float(cam.ExposureTime.get()) / 1000.0
        print(f"Locked exposure: {exp_ms:.2f} ms")

        stations: list[dict[str, Any]] = []
        qa_tiles: list[tuple[np.ndarray, str]] = []
        anchor_start_rec: dict[str, Any] | None = None
        total_stations = len(zoom_stops) * len(focus_std) + (len(focus_200) - len(focus_std)) + 1
        st_idx = 0
        z_mid_qa = zoom_stops[len(zoom_stops) // 2][0]

        for z_idx, (z_step, f_nom) in enumerate(zoom_stops):
            pz, ez = rig.move_safe("zoom", z_step)
            if ez != "E0":
                raise RuntimeError(f"Zoom move error at {z_step}: {ez}")
            focus_list = focus_200 if z_step == z_tele else focus_std
            n_frames = 5 if z_step == z_tele else 3
            for f_step in focus_list:
                st_idx += 1
                pf, ef = rig.move_safe("focus", f_step)
                if ef != "E0":
                    raise RuntimeError(f"Focus move error at {f_step}: {ef}")
                st_dir = out_dir / f"z{z_step:05d}_f{f_step:05d}"
                st_dir.mkdir(parents=True, exist_ok=True)
                burst = grab_burst(cam, n_frames)
                frame_means = []
                sat_total = 0
                for fi, arr in enumerate(burst):
                    save_mono12_tiff(st_dir / f"frame_{fi:02d}.tiff", arr)
                    frame_means.append(round(float(arr.mean()), 2))
                    sat_total += int(np.count_nonzero(arr >= 4095))
                master = np.mean(burst, axis=0)
                st_stats = compute_mono12_stats(np.rint(master).astype(np.uint16), flip180=flip180)
                flicker_pct = round(100.0 * (max(frame_means) - min(frame_means)) / max(float(np.mean(frame_means)), 1.0), 3)
                temps = read_camera_temps(cam)
                rec = {
                    "index": st_idx,
                    "tag": f"z{z_step:05d}_f{f_step:05d}",
                    "zoom_step": int(pz),
                    "f_est_mm": f_nom,
                    "focus_step": int(pf),
                    "zoom_err": ez,
                    "focus_err": ef,
                    "n_frames": n_frames,
                    "exposure_ms": exp_ms,
                    "sensor_temp_c": temps["sensor_temp_c"],
                    "mainboard_temp_c": temps["mainboard_temp_c"],
                    "tec_enable": temps["tec_enable"],
                    "zoom_motor_temp_c": rig.get_temp("zoom"),
                    "focus_motor_temp_c": rig.get_temp("focus"),
                    "frame_means": frame_means,
                    "flicker_pct": flicker_pct,
                    "sat_px_any_frame": sat_total,
                    **st_stats,
                }
                stations.append(rec)
                if (z_step, f_step) == anchor_pair:
                    anchor_start_rec = rec
                if (z_step, f_step) in ((z_wide, f_inf), (z_wide, f_near), (z_mid_qa, f_inf), (z_tele, f_inf), (z_tele, f_near)):
                    qa_tiles.append((macro_upright(master, p=args.mla_block, flip180=flip180), f"z={z_step} (~{f_nom:.0f}mm) f={f_step} m={st_stats['mean']:.0f} sat={sat_total}"))
                elapsed = time.time() - t_start
                print(
                    f"[{st_idx:2d}/{total_stations}] z={pz} (~{f_nom:3.0f}mm) f={pf} ({n_frames}f) | "
                    f"mean={st_stats['mean']:6.1f} p995={st_stats['p995']:4d} max={st_stats['max']:4d} sat={sat_total} "
                    f"flk={flicker_pct:.2f}% T={temps['sensor_temp_c']}C | {elapsed:5.1f}s"
                )

        # Final repeat anchor, 5 frames
        st_idx += 1
        az, af = anchor_pair
        pz, ez = rig.move_safe("zoom", az)
        pf, ef = rig.move_safe("focus", af)
        anc_dir = out_dir / f"anchor_end_z{az:05d}_f{af:05d}"
        anc_dir.mkdir(parents=True, exist_ok=True)
        burst = grab_burst(cam, 5)
        frame_means = []
        sat_total = 0
        for fi, arr in enumerate(burst):
            save_mono12_tiff(anc_dir / f"frame_{fi:02d}.tiff", arr)
            frame_means.append(round(float(arr.mean()), 2))
            sat_total += int(np.count_nonzero(arr >= 4095))
        master_anc = np.mean(burst, axis=0)
        anc_stats = compute_mono12_stats(np.rint(master_anc).astype(np.uint16), flip180=flip180)
        flicker_pct = round(100.0 * (max(frame_means) - min(frame_means)) / max(float(np.mean(frame_means)), 1.0), 3)
        temps_end = read_camera_temps(cam)
        drift_pct = None
        if anchor_start_rec is not None:
            drift_pct = round(100.0 * (anc_stats["mean"] - anchor_start_rec["mean"]) / max(anchor_start_rec["mean"], 1.0), 3)
        anchor_end_rec = {
            "index": st_idx,
            "tag": f"anchor_end_z{az:05d}_f{af:05d}",
            "zoom_step": int(pz),
            "f_est_mm": zoom_stops[0][1],
            "focus_step": int(pf),
            "zoom_err": ez,
            "focus_err": ef,
            "n_frames": 5,
            "exposure_ms": exp_ms,
            "sensor_temp_c": temps_end["sensor_temp_c"],
            "mainboard_temp_c": temps_end["mainboard_temp_c"],
            "tec_enable": temps_end["tec_enable"],
            "zoom_motor_temp_c": rig.get_temp("zoom"),
            "focus_motor_temp_c": rig.get_temp("focus"),
            "frame_means": frame_means,
            "flicker_pct": flicker_pct,
            "sat_px_any_frame": sat_total,
            "drift_vs_start_pct": drift_pct,
            **anc_stats,
        }
        stations.append(anchor_end_rec)
        qa_tiles.append((macro_upright(master_anc, p=args.mla_block, flip180=flip180), f"ANCHOR END z={az} f={af} drift={drift_pct:+.2f}% sat={sat_total}"))
        total_elapsed = time.time() - t_start
        print(f"[{st_idx:2d}/{total_stations}] ANCHOR END z={pz} f={pf} (5f) | mean={anc_stats['mean']:.1f} drift={drift_pct:+.3f}% sat={sat_total} | total={total_elapsed:.1f}s")

        qa_jpg = out_dir / "white_matrix_qa.jpg"
        make_post_qa_montage(qa_tiles, qa_jpg)

        total_frames = sum(s["n_frames"] for s in stations)
        max_sat = max(s["sat_px_any_frame"] for s in stations)
        max_flk = max(s["flicker_pct"] for s in stations)
        summary = {
            "session_start": ts_str,
            "duration_sec": round(total_elapsed, 1),
            "camera": {**cam_meta, "mla_block": args.mla_block, "flip180": flip180},
            "exposure_ms": exp_ms,
            "compact": args.compact,
            "zoom_stops": zoom_stops,
            "focus_std": focus_std,
            "focus_200": focus_200,
            "total_stations": len(stations),
            "total_frames": total_frames,
            "max_sat_px_any_frame": max_sat,
            "max_flicker_pct": max_flk,
            "anchor_drift_pct": drift_pct,
            "rig_config_calibrated_at": rig.cfg.get("calibrated_at"),
            "stations": stations,
        }
        write_json_atomic(out_dir / "white_matrix_summary.json", summary, allow_nan=False, indent=2)

        orient_str = "180-deg inverted" if flip180 else "0-deg upright"
        write_capture_note(
            out_dir / "capture_note.txt",
            session=out_dir.name,
            camera_model=str(cam_meta["model"]),
            camera_sn=str(cam_meta["sn"]),
            pixel_format=f"Mono12 (uint16 right-aligned), {orient_str}",
            resolution=f"{cam_meta['width']}x{cam_meta['height']}",
            exposure_ms=exp_ms,
            gain_db=0.0,
            black_level_sdk_units=80.0,
            measured_dark_mean_dn=None,
            aperture_note="Nikon AF-S 70-200mm f/2.8E FL ED VR (electronic EM diaphragm locked open at F2.8, VR unpowered)",
            lens_mla_moved=f"MLA {args.mla_block}x{args.mla_block} (grid calibrated_at={rig.cfg.get('calibrated_at')}); motorized sweep",
            extra_lines=[
                f"TEC: Enable={temps_end['tec_enable']}, SensorTemp={temps0['sensor_temp_c']} -> {temps_end['sensor_temp_c']} C",
                "Light source: MacBook Air IPS LCD full white (~45-50% brightness, auto-brightness & sleep disabled), vertical 15-20 cm in front of lens",
                f"Matrix ({tag_grid}): zooms [{z_wide}..{z_tele}] x focuses [{f_near}..{f_inf}] (200mm z={z_tele} dense x5f; others x3f) + end repeat anchor {anchor_pair} x5f",
                f"Totals: {len(stations)} stations, {total_frames} frames, duration={total_elapsed:.1f}s",
                f"QA summary: max_sat_px_any_frame={max_sat}, max_flicker_pct={max_flk:.3f}%, anchor_drift_pct={drift_pct:+.3f}%",
            ],
        )
        print(f"DONE! Saved summary, capture_note.txt, and {qa_jpg}")
    finally:
        cam.close_device()
        rig.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
