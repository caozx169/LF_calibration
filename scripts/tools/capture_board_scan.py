"""Automated multi-focus & multi-zoom Mono12 capture for 30 m calibration boards on MARS-6500 + dual EAFN.

Features:
  - Mandatory 15-second pre-scan zoom anchor check (per motorized_rig_manual.md).
  - Real-time passerby rejection per station via consecutive-frame trimmed MAD on central 50% ROI.
  - Interleaved focus sweep order (even descending + odd ascending, all approached via +250 overshoot)
    so time drift is orthogonal to disparity sign.
  - Auto-peaks shorter focal lengths (153 / 120 / 85 mm) before bracketing +/-450 focus steps.
  - Logs full per-station stats, board-ROI saturation check, TEC sensor temperature, capture_note.txt,
    and saves a 6-panel upright visual QA montage.
"""

from __future__ import annotations

import argparse
import datetime
import inspect
import math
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

import calibrate_rig_limits as crl  # noqa: E402
import capture_white_matrix as cwm  # noqa: E402
from lf_common.camera import resolve_mars_serial  # noqa: E402
from lf_common.io import write_capture_note, write_json_atomic  # noqa: E402
from lf_common.rig import DualRigController  # noqa: E402


def _open_mars_for_scan(*, serial: str | None, mla_block: int, rig_cfg: dict[str, Any]) -> tuple[Any, Any, dict[str, Any]]:
    sig = inspect.signature(cwm.open_mars6500)
    if len(sig.parameters) == 0:
        return cwm.open_mars6500()
    return cwm.open_mars6500(serial=serial, mla_block=mla_block, rig_cfg=rig_cfg)


def grab_clean_burst(
    cam,
    n_frames: int = 3,
    max_retries: int = 6,
    mad_thresh: float = 4.0,
    mla_block: int = 13,
    flip180: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray], float, int]:
    """Grab n_frames burst and retry if central-50% inter-frame robust_MAD indicates a passerby."""
    last_raw: list[np.ndarray] = []
    last_mac: list[np.ndarray] = []
    last_mad = 999.0
    for attempt in range(max_retries):
        raws = cwm.grab_burst(cam, n_frames)
        macs = [cwm.macro_upright(f, p=mla_block, flip180=flip180) for f in raws]
        mads = [crl.robust_mad(macs[i], macs[i + 1], crop=0.25, keep_frac=0.85) for i in range(len(macs) - 1)]
        worst_mad = max(mads) if mads else 0.0
        last_raw, last_mac, last_mad = raws, macs, worst_mad
        if worst_mad <= mad_thresh:
            return raws, macs, worst_mad, attempt
        print(f"      [motion-reject {attempt + 1}/{max_retries}] central inter-frame MAD={worst_mad:.2f} > {mad_thresh:.1f} DN, waiting 1.2s...")
        time.sleep(1.2)
    return last_raw, last_mac, last_mad, max_retries


def board_roi_stats(
    raw_arr: np.ndarray,
    macro_up: np.ndarray,
    half_view_px: int = 100,
    mla_block: int = 13,
    flip180: bool = True,
) -> dict[str, Any]:
    """Compute board-centered ROI stats (in upright coordinates) + sharpness."""
    h, w = macro_up.shape
    cy, cx = h // 2, w // 2
    hp = int(round(half_view_px * (13.0 / mla_block)))
    y0, y1 = max(0, cy - hp), min(h, cy + hp)
    x0, x1 = max(0, cx - hp), min(w, cx + hp)
    roi_m = macro_up[y0:y1, x0:x1]
    ten, lap = crl.sharpness(roi_m)

    raw_up = raw_arr[::-1, ::-1] if flip180 else raw_arr
    ry0, ry1 = y0 * mla_block, min(raw_up.shape[0], y1 * mla_block)
    rx0, rx1 = x0 * mla_block, min(raw_up.shape[1], x1 * mla_block)
    roi_raw = raw_up[ry0:ry1, rx0:rx1]
    return {
        "board_macro_mean": round(float(roi_m.mean()), 2),
        "board_macro_p05": round(float(np.percentile(roi_m, 5)), 1),
        "board_macro_p95": round(float(np.percentile(roi_m, 95)), 1),
        "board_macro_p99": round(float(np.percentile(roi_m, 99)), 1),
        "board_raw_max": int(roi_raw.max()),
        "board_raw_sat_px": int(np.count_nonzero(roi_raw >= 4095)),
        "full_raw_sat_px": int(np.count_nonzero(raw_arr >= 4095)),
        "tenengrad": round(float(ten), 2),
        "lap_var": round(float(lap), 2),
    }


def auto_peak_focus(
    rig: DualRigController,
    cam,
    f_center: int = 32750,
    half_span: int = 450,
    step: int = 150,
    mla_block: int = 13,
    flip180: bool = True,
) -> int:
    lo = max(int(rig.cfg["motors"]["focus"]["soft_min"]), f_center - half_span)
    hi = min(int(rig.cfg["motors"]["focus"]["soft_max"]), f_center + half_span)
    bf, bt = f_center, -1.0
    hp = int(round(100 * (13.0 / mla_block)))
    for ft in range(hi, lo - 1, -step):
        pf, ef = rig.move_safe("focus", ft)
        if ef != "E0":
            raise RuntimeError(f"Focus move error at f={ft}: {ef}")
        raws = cwm.grab_burst(cam, 1)
        m_up = cwm.macro_upright(raws[0], p=mla_block, flip180=flip180)
        h, w = m_up.shape
        t, _ = crl.sharpness(m_up[h // 2 - hp : h // 2 + hp, w // 2 - hp : w // 2 + hp])
        if t > bt:
            bf, bt = pf, t
    return int(bf)


def build_scan_plan(mode: str, f_peak_200: int, rig: DualRigController) -> tuple[list[tuple[int, int, str]], list[tuple[int, float]]]:
    """Return (200mm focus sequence [(zoom, focus, tag), ...], extra zoom sweeps [(zoom, f_nom_mm), ...])."""
    zc = rig.cfg["motors"]["zoom"]
    fc = rig.cfg["motors"]["focus"]
    z200 = int(zc["soft_min"])
    z_hi = int(zc.get("overshoot_safe_max", int(zc["soft_max"]) - 250))
    z_span = max(1, z_hi - z200)
    f_lo = int(fc["soft_min"])
    f_hi = int(fc["soft_max"])

    def z_at(frac: float) -> int:
        return int(round(z200 + frac * z_span))

    def clamp_unique(offs: list[int]) -> list[int]:
        out: list[int] = []
        for o in offs:
            v = int(max(f_lo, min(f_hi, f_peak_200 + o)))
            if v not in out:
                out.append(v)
        return out

    if mode == "board3_main":
        offs = (
            [1000, 900, 800, 700, 600, 500, 400]
            + list(range(300, -301, -40))
            + [-380, -450, -520, -590, -660, -730, -800]
        )
        all_f = clamp_unique(offs)
        even_desc = all_f[0::2]
        odd_asc = all_f[1::2][::-1]
        seq = (
            [(z200, f_peak_200, "anchor_start")]
            + [(z200, f, "sweep_desc") for f in even_desc]
            + [(z200, f_peak_200, "anchor_mid")]
            + [(z200, f, "sweep_asc") for f in odd_asc]
            + [(z200, f_peak_200, "anchor_post200")]
        )
        extra_zooms = [(z_at(0.25), 153.0), (z_at(0.50), 120.0), (z_at(0.875), 85.0)]
        return seq, extra_zooms
    if mode == "board3_rot90":
        steps = clamp_unique([600, 400, 240, 120, 40, 0, -40, -120, -240, -400, -600])
        seq = [(z200, f_peak_200, "anchor_start")] + [(z200, f, "rot90") for f in steps] + [(z200, f_peak_200, "anchor_end")]
        return seq, []
    if mode == "board2_quad":
        steps = clamp_unique([800, 600, 400, 280, 200, 120, 40, 0, -40, -120, -200, -280, -400, -600, -800])
        seq = [(z200, f_peak_200, "anchor_start")] + [(z200, f, "quad200") for f in steps] + [(z200, f_peak_200, "anchor_post200")]
        extra_zooms = [(z_at(0.50), 120.0), (z_at(0.875), 85.0)]
        return seq, extra_zooms
    if mode == "offaxis":
        steps = clamp_unique([300, 150, 60, 0, -60, -150, -300])
        seq = [(z200, f, "offaxis") for f in steps]
        return seq, []
    raise ValueError(f"Unknown mode: {mode}")


def save_qa_montage(tiles: list[tuple[np.ndarray, str]], out_path: pathlib.Path) -> None:
    cols = 3
    rows = max(1, math.ceil(len(tiles) / cols))
    canvas = Image.new("RGB", (480 * cols, 360 * rows), (16, 16, 20))
    for i, (m_up, label) in enumerate(tiles[: cols * rows]):
        lo, hi = float(np.percentile(m_up, 1)), float(np.percentile(m_up, 99.5))
        u8 = np.clip((m_up - lo) / max(hi - lo, 1.0) * 255.0, 0, 255).astype(np.uint8)
        im = Image.fromarray(u8).resize((480, 360), Image.BILINEAR).convert("RGB")
        dr = ImageDraw.Draw(im)
        dr.line([(230, 180), (250, 180)], fill=(255, 60, 60), width=1)
        dr.line([(240, 170), (240, 190)], fill=(255, 60, 60), width=1)
        dr.rectangle([0, 0, 480, 24], fill=(0, 0, 0))
        dr.text((6, 5), label, fill=(255, 255, 0))
        canvas.paste(im, ((i % cols) * 480, (i // cols) * 360))
    canvas.save(str(out_path), quality=90)


def main() -> int:
    parser = argparse.ArgumentParser(description="Automated 30m board focus/zoom scanner")
    parser.add_argument("--mode", type=str, default="board3_main", choices=["board3_main", "board3_rot90", "board2_quad", "offaxis"])
    parser.add_argument("--tag", type=str, default="", help="Optional extra tag for folder name (e.g. TL/TR/BL/BR)")
    parser.add_argument("--mla-block", type=int, default=13, choices=[9, 13], help="MLA macro-block size (13 or 9)")
    parser.add_argument("--sn", "--camera-sn", dest="camera_sn", type=str, default="", help="Override MARS-6500 serial number")
    parser.add_argument("--no-flip180", action="store_true", help="Camera mounted 0-deg upright (e.g. 9x9 CFR24070002)")
    parser.add_argument("--exp-ms", type=float, default=30.0, help="Fixed exposure in ms (50Hz multiple recommended)")
    parser.add_argument("--f-peak", type=int, default=None, help="Estimated 200mm focus peak step (auto-detected if omitted)")
    parser.add_argument("--n-frames", type=int, default=3, help="Frames per station")
    parser.add_argument("--out-dir", type=str, default="", help="Override output directory")
    args = parser.parse_args()

    flip180 = not args.no_flip180
    rig = DualRigController()
    z200 = int(rig.cfg["motors"]["zoom"]["soft_min"])
    f_lo_lim = int(rig.cfg["motors"]["focus"]["soft_min"])
    f_hi_lim = int(rig.cfg["motors"]["focus"]["soft_max"])
    target_sn = resolve_mars_serial(serial=args.camera_sn, mla_block=args.mla_block, rig_cfg=rig.cfg)
    dm, cam, cam_meta = _open_mars_for_scan(serial=target_sn, mla_block=args.mla_block, rig_cfg=rig.cfg)
    try:
        cam.ExposureTime.set(args.exp_ms * 1000.0)
        exp_ms = float(cam.ExposureTime.get()) / 1000.0
        temps0 = cwm.read_camera_temps(cam)

        if args.f_peak is None:
            _, ez_pk = rig.move_safe("zoom", z200)
            if ez_pk != "E0":
                raise RuntimeError(f"Zoom move error at z={z200}: {ez_pk}")
            f_guess = int(round(f_lo_lim + 900 * (f_hi_lim - f_lo_lim) / 5050.0))
            f_peak_200 = auto_peak_focus(rig, cam, f_center=f_guess, half_span=600, step=100, mla_block=args.mla_block, flip180=flip180)
            f_peak_200 = auto_peak_focus(rig, cam, f_center=f_peak_200, half_span=120, step=40, mla_block=args.mla_block, flip180=flip180)
            print(f"Auto-detected 200mm focus peak: f_peak={f_peak_200}")
        else:
            f_peak_200 = int(args.f_peak)

        day_str = datetime.datetime.now().strftime("%Y%m%d")
        ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = f"_{args.tag}" if args.tag else ""
        out_dir = pathlib.Path(args.out_dir) if args.out_dir else pathlib.Path(rf"D:\{day_str}_{args.mode}_{args.mla_block}x{args.mla_block}{suffix}_30m_{ts_str}_{cam_meta['sn']}")
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Session: {out_dir} | mla={args.mla_block}x{args.mla_block} flip180={flip180} | exp={exp_ms:.1f} ms | f_peak={f_peak_200} | temps={temps0}")

        # 1. Mandatory 15-second pre-scan zoom anchor check (per motorized_rig_manual.md)
        print("=== PRE-SCAN 15s ZOOM ANCHOR CHECK ===")
        pf0, ef0 = rig.move_safe("focus", f_peak_200)
        if ef0 != "E0":
            raise RuntimeError(f"Pre-scan focus move failed at f={f_peak_200}: {ef0}")
        pz0, ez0 = rig.move_safe("zoom", z200)
        if ez0 != "E0":
            raise RuntimeError(f"Pre-scan zoom move failed at z={z200}: {ez0}")
        _, m_pre0_list, sm_pre0, _ = grab_clean_burst(cam, 2, mla_block=args.mla_block, flip180=flip180)
        m_pre0 = m_pre0_list[-1]
        _, ez_detour = rig.move_safe("zoom", z200 + 250, use_overshoot=False)
        if ez_detour != "E0":
            raise RuntimeError(f"Pre-scan zoom detour failed at z={z200 + 250}: {ez_detour}")
        pz1, ez1 = rig.move_safe("zoom", z200, use_overshoot=False)
        _, m_pre1_list, sm_pre1, _ = grab_clean_burst(cam, 2, mla_block=args.mla_block, flip180=flip180)
        m_pre1 = m_pre1_list[-1]
        sc_pre, cc_pre = crl.est_scale(m_pre0, m_pre1, 0.98, 1.02)
        pre_slip_steps = round(abs(math.log(sc_pre) / 0.000318), 2)
        print(f"Pre-scan zoom anchor ({pz0}->{pz1}, {ez0}/{ez1}): scale={sc_pre:.5f} (~{pre_slip_steps:.2f} st), cc={cc_pre:.5f}, sm={sm_pre0:.2f}/{sm_pre1:.2f}")
        if pre_slip_steps > 3.0 or ez0 != "E0" or ez1 != "E0":
            raise RuntimeError(f"Pre-scan zoom anchor check FAILED: slip={pre_slip_steps} steps, err={ez0}/{ez1}")

        seq_200, extra_zooms = build_scan_plan(args.mode, f_peak_200, rig)
        t_start = time.time()
        stations: list[dict[str, Any]] = []
        qa_tiles: list[tuple[np.ndarray, str]] = []
        anchor0_mac: np.ndarray | None = None
        st_idx = 0

        def capture_station(z_tgt: int, f_tgt: int, tag: str, f_nom_mm: float) -> dict[str, Any]:
            nonlocal st_idx, anchor0_mac
            st_idx += 1
            pz, ez = rig.move_safe("zoom", z_tgt)
            pf, ef = rig.move_safe("focus", f_tgt)
            if ez != "E0" or ef != "E0":
                raise RuntimeError(f"Motor error at z={z_tgt}({ez}), f={f_tgt}({ef})")
            raws, macs, inter_mad, retries = grab_clean_burst(cam, args.n_frames, mla_block=args.mla_block, flip180=flip180)
            st_dir = out_dir / f"s{st_idx:03d}_z{pz:05d}_f{pf:05d}_{tag}"
            st_dir.mkdir(parents=True, exist_ok=True)
            for fi, arr in enumerate(raws):
                cwm.save_mono12_tiff(st_dir / f"frame_{fi:02d}.tiff", arr)
            master_m = np.mean(macs, axis=0)
            bstats = board_roi_stats(raws[0], master_m, mla_block=args.mla_block, flip180=flip180)
            temps = cwm.read_camera_temps(cam)
            rec: dict[str, Any] = {
                "index": st_idx,
                "dir": st_dir.name,
                "tag": tag,
                "zoom_step": int(pz),
                "f_est_mm": f_nom_mm,
                "focus_step": int(pf),
                "zoom_err": ez,
                "focus_err": ef,
                "n_frames": args.n_frames,
                "exposure_ms": exp_ms,
                "inter_frame_mad_dn": round(inter_mad, 3),
                "passerby_retries": int(retries),
                "sensor_temp_c": temps["sensor_temp_c"],
                "tec_enable": temps["tec_enable"],
                "zoom_motor_temp_c": rig.get_temp("zoom"),
                "focus_motor_temp_c": rig.get_temp("focus"),
                "elapsed_s": round(time.time() - t_start, 1),
                **bstats,
            }
            if tag == "anchor_start":
                anchor0_mac = master_m
            elif tag.startswith("anchor_") and anchor0_mac is not None:
                sc_a, cc_a = crl.est_scale(anchor0_mac, master_m, 0.98, 1.02)
                rec["anchor_scale_vs_start"] = round(sc_a, 5)
                rec["anchor_cc_vs_start"] = round(cc_a, 5)
                rec["anchor_mad_vs_start"] = round(crl.robust_mad(anchor0_mac, master_m, crop=0.25), 3)
            stations.append(rec)
            print(
                f"[{st_idx:2d}] {tag:14s} z={pz} (~{f_nom_mm:3.0f}mm) f={pf} | "
                f"ten={bstats['tenengrad']:8.1f} bMax={bstats['board_raw_max']:4d} bSat={bstats['board_raw_sat_px']} "
                f"iMAD={inter_mad:.2f}(r={retries}) T={temps['sensor_temp_c']}C | {rec['elapsed_s']:5.1f}s"
            )
            return {"rec": rec, "macro": master_m}

        print(f"=== PART A: 200mm (z={z200}) SCAN ({len(seq_200)} stations) ===")
        for idx_s, (z_t, f_t, tag) in enumerate(seq_200):
            res = capture_station(z_t, f_t, tag, 195.0)
            if idx_s in (0, 1, len(seq_200) // 2, len(seq_200) - 2):
                qa_tiles.append((res["macro"], f"200mm f={f_t} ({tag}) ten={res['rec']['tenengrad']:.0f} bSat={res['rec']['board_raw_sat_px']}"))

        if extra_zooms:
            print(f"=== PART B: MULTI-ZOOM MINI-SWEEPS ({len(extra_zooms)} focal lengths) ===")
            for z_t, f_nom in extra_zooms:
                _, ez_b = rig.move_safe("zoom", z_t)
                if ez_b != "E0":
                    raise RuntimeError(f"Zoom move error at z={z_t}: {ez_b}")
                f_pk_z = auto_peak_focus(rig, cam, f_center=f_peak_200, half_span=450, step=150, mla_block=args.mla_block, flip180=flip180)
                print(f"  Zoom {z_t} (~{f_nom:.0f}mm) auto-peak f={f_pk_z}")
                offsets = [450, 300, 150, 0, -150, -300, -450]
                for off in offsets:
                    ft = max(f_lo_lim, min(f_hi_lim, f_pk_z + off))
                    res = capture_station(z_t, ft, f"z{int(f_nom)}mm", f_nom)
                    if off == 0:
                        qa_tiles.append((res["macro"], f"{int(f_nom)}mm z={z_t} f={ft} ten={res['rec']['tenengrad']:.0f} bSat={res['rec']['board_raw_sat_px']}"))

            res_end = capture_station(z200, f_peak_200, "anchor_end", 195.0)
            print(
                f"=== END ANCHOR CHECK vs START: scale={res_end['rec'].get('anchor_scale_vs_start')}, "
                f"cc={res_end['rec'].get('anchor_cc_vs_start')}, MAD={res_end['rec'].get('anchor_mad_vs_start')} ==="
            )

        total_elapsed = time.time() - t_start
        temps_end = cwm.read_camera_temps(cam)
        qa_jpg = out_dir / "scan_qa_montage.jpg"
        save_qa_montage(qa_tiles, qa_jpg)

        max_bsat = max(s["board_raw_sat_px"] for s in stations)
        total_retries = sum(s["passerby_retries"] for s in stations)
        summary = {
            "session": out_dir.name,
            "mode": args.mode,
            "duration_sec": round(total_elapsed, 1),
            "camera": {**cam_meta, "mla_block": args.mla_block, "flip180": flip180},
            "exposure_ms": exp_ms,
            "z200_step": z200,
            "f_peak_200": f_peak_200,
            "pre_scan_zoom_anchor_slip_steps": pre_slip_steps,
            "total_stations": len(stations),
            "total_frames": sum(s["n_frames"] for s in stations),
            "max_board_raw_sat_px": max_bsat,
            "total_passerby_retries": total_retries,
            "rig_config_calibrated_at": rig.cfg.get("calibrated_at"),
            "stations": stations,
        }
        write_json_atomic(out_dir / "scan_summary.json", summary, allow_nan=False, indent=2)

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
            lens_mla_moved=f"MLA {args.mla_block}x{args.mla_block}; rig calibrated_at={rig.cfg.get('calibrated_at')}, z200={z200}, f_peak_200={f_peak_200}",
            extra_lines=[
                f"Mode: {args.mode} | Tag: {args.tag or 'none'}",
                f"TEC: Enable={temps_end['tec_enable']}, SensorTemp={temps0['sensor_temp_c']} -> {temps_end['sensor_temp_c']} C",
                "Target: ~30m corridor matte board, centered in FoV",
                f"Pre-scan 15s zoom anchor slip: {pre_slip_steps:.2f} steps (scale={sc_pre:.5f}, cc={cc_pre:.5f})",
                f"Totals: {len(stations)} stations, {sum(s['n_frames'] for s in stations)} frames, duration={total_elapsed:.1f}s",
                f"QA: max_board_raw_sat_px={max_bsat}, total_passerby_retries={total_retries}",
            ],
        )
        print(f"DONE! Saved {len(stations)} stations, scan_summary.json, capture_note.txt, and {qa_jpg}")
    finally:
        cam.close_device()
        rig.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
