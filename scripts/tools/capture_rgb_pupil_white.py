"""Experiment A capture tool: RGB (Blue/Green/Red) pure-color MacBook white-field with black pupil cards.

Designed for Daheng MARS-6500 9x9 (SN: CFR24070002, chromed, Mono12, BL=80, Gain=0 dB, ReverseXY=False).
Motors are read-only and NEVER moved.

Workflow (recommended card-outer order to eliminate knife-edge / pinhole re-insertion jitter across wavelengths):
  1. Empty slot (OPEN): capture BLUE, GREEN, RED with --exp-ms auto
     (auto-picks zero-clipping exposure targeting OPEN center net ~2250 ADU in [2000, 2500] ADU,
     and locks each color's exposure into session_state.json).
  2. Insert black M3_ap18mm ONCE: capture BLUE, GREEN, RED with --exp-ms locked --frames 15.
  3. Insert black M4_half_L ONCE: capture BLUE, GREEN, RED with --exp-ms locked --frames 5.
  4. Optional OPEN_end drift check (3 frames each), then cover lens (M8 + black cloth) and run
     --mode dark to capture 10-frame matched same-temperature darks for all locked exposures.

Also supports color-outer order seamlessly (--exp-ms auto on OPEN, --exp-ms locked on M3/M4).
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import sys
import time
from typing import Any

import cv2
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
    read_camera_temps as _read_camera_temps,
)
from lf_common.io import (  # noqa: E402
    compute_u16_histogram_stats,
    write_capture_note,
    write_json_atomic as _write_json_atomic,
    write_tiff_u16_atomic as _write_tiff_u16_atomic,
)
from lf_common.rig import read_motors_readonly as _read_motors_readonly  # noqa: E402


def local_now_str() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_tiff_u16_atomic(path: pathlib.Path, arr: np.ndarray) -> tuple[int, str]:
    """Atomically write uncompressed 16-bit little-endian Baseline TIFF 6.0."""
    nbytes, sha = _write_tiff_u16_atomic(path, arr, compute_sha256=True)
    return nbytes, sha or ""


def write_json_atomic(path: pathlib.Path, obj: dict[str, Any]) -> None:
    _write_json_atomic(path, obj, allow_nan=True)


def read_camera_temps(cam: Any) -> dict[str, Any]:
    return _read_camera_temps(cam)


def read_motors_readonly(*, mock: bool = False) -> dict[str, Any]:
    return _read_motors_readonly(mock=mock)


def open_camera_auto(
    force_ip: str = "192.168.102.12",
    target_sn: str | None = "CFR24070002",
    *,
    backend: CameraBackend | None = None,
) -> tuple[Any, CameraBackend, dict[str, Any]]:
    cam = backend if backend is not None else DahengCameraBackend()
    has_sn = bool(target_sn is not None and str(target_sn).strip() != "")
    info = cam.open(
        serial=str(target_sn).strip() if has_sn else None,
        allow_index_fallback=not has_sn,
        force_ip=force_ip or None,
    )
    return getattr(cam, "_dm", None), cam, info


def configure_camera(cam: CameraBackend, black_level: float = 80.0) -> None:
    configure_mars_mono12(
        cam,
        exp_ms=None,
        black_level=float(black_level),
        gain_db=0.0,
        reverse_xy=False,
        disable_frame_rate_limit=True,
    )


def grab_frames_clean(
    cam: CameraBackend,
    exp_ms: float,
    n_frames: int,
    flush_frames: int = 2,
) -> tuple[list[np.ndarray], float, list[dict[str, Any]]]:
    cam.set_feature("ExposureTime", float(exp_ms) * 1000.0)
    exp_rb_ms = round(float(cam.get_feature("ExposureTime")) / 1000.0, 3)
    cam.flush_queue()
    cam.stream_on()
    timeout_ms = max(5000, int(exp_ms * 4 + 4000))
    frames: list[np.ndarray] = []
    meta: list[dict[str, Any]] = []
    t_prev = None
    try:
        for _ in range(flush_frames):
            _ = cam.get_image(timeout_ms=timeout_ms)
        for fi in range(n_frames):
            raw = cam.get_image(timeout_ms=timeout_ms)
            t_now = time.perf_counter()
            if raw.is_timeout or raw.is_incomplete or raw.data is None:
                raise RuntimeError(f"Grab failed at exp={exp_ms}ms frame={fi}")
            arr = np.ascontiguousarray(raw.data, dtype=np.uint16)
            dt_ms = round((t_now - t_prev) * 1000.0, 2) if t_prev is not None else None
            t_prev = t_now
            frames.append(arr)
            meta.append(
                {
                    "index": fi,
                    "dt_wall_ms": dt_ms,
                    "frame_id": int(raw.frame_id) if raw.frame_id is not None else fi,
                }
            )
    finally:
        cam.stream_off()
    return frames, exp_rb_ms, meta


def fast_frame_stats(arr: np.ndarray) -> dict[str, Any]:
    arr_np = np.asarray(arr)
    st = compute_u16_histogram_stats(
        arr_np,
        sat_threshold=4090,
        clip_to_4095=True,
        include_p999=True,
        include_dual_sat=True,
    )
    mean_v = float(arr_np.mean()) if st["max_adu"] > 4095 else float(st["mean_adu"])
    return {
        "min": st["min_adu"],
        "p01": st["p01_adu"],
        "p50": st["p50_adu"],
        "mean": round(mean_v, 3),
        "p99": st["p99_adu"],
        "p999": st["p999_adu"],
        "max": st["max_adu"],
        "sat4090": st["sat4090_cnt"],
        "sat4095": st["sat4095_cnt"],
        "n_zero": st["zero_cnt"],
    }


def zone_9_means(img: np.ndarray, box: int = 1000) -> dict[str, float]:
    h, w = img.shape
    eff = max(2, min(int(box), h, w))
    cy, cx = h // 2, w // 2
    hb = eff // 2
    rois = {
        "center": img[cy - hb : cy + hb, cx - hb : cx + hb],
        "top": img[:eff, cx - hb : cx + hb],
        "bottom": img[h - eff :, cx - hb : cx + hb],
        "left": img[cy - hb : cy + hb, :eff],
        "right": img[cy - hb : cy + hb, w - eff :],
        "TL": img[:eff, :eff],
        "TR": img[:eff, w - eff :],
        "BL": img[h - eff :, :eff],
        "BR": img[h - eff :, w - eff :],
    }
    return {k: round(float(v.mean()), 2) for k, v in rois.items()}


def round_clean_exposure_ms(val_ms: float) -> float:
    """Round exposure cleanly (1 ms for <20 ms, 5 ms for 20-100 ms, 10 ms for >100 ms)."""
    val_ms = max(2.0, min(1000.0, float(val_ms)))
    if val_ms < 20.0:
        return max(2.0, round(val_ms))
    if val_ms <= 100.0:
        return max(20.0, round(val_ms / 5.0) * 5.0)
    return min(1000.0, round(val_ms / 10.0) * 10.0)


def auto_pick_open_exposure(
    cam,
    init_ms: float = 40.0,
    dark_pedestal: float = 95.0,
    target_center_net: float = 2050.0,
    max_p999_raw: float = 3250.0,
    hot_px_tol: int = 20,
) -> tuple[float, dict[str, Any], float]:
    """Select clean zero-clipping exposure targeting OPEN micro-cell center net ~2000-2500 ADU.

    Note: macro center-box mean is ~0.82x the microlens peak center and edge midpoints are ~1.13x peak,
    so targeting macro center mean ~2050 ADU with p999 <= 3250 ADU places the microlens cell center
    cleanly in [2000, 2500] ADU with >800 ADU headroom below 4095.
    Tolerates <= hot_px_tol isolated sensor hot pixels (CFR24070002 has 1 fixed hot pixel).
    """
    exp_try = round_clean_exposure_ms(init_ms)
    for _ in range(5):
        frames, exp_rb, _ = grab_frames_clean(cam, exp_try, n_frames=1, flush_frames=2)
        arr = frames[0]
        st = fast_frame_stats(arr)
        zs = zone_9_means(arr)
        ctr_net = max(10.0, float(zs["center"]) - dark_pedestal)
        p999_net = max(10.0, float(st["p999"]) - dark_pedestal)
        print(
            f"  [auto-exp] try={exp_rb:6.1f} ms -> center_mean_net={ctr_net:7.1f}, "
            f"p999={st['p999']}, sat4090={st['sat4090']}"
        )
        if st["sat4090"] > hot_px_tol or st["p999"] >= 3950:
            exp_try = round_clean_exposure_ms(exp_rb * 0.45)
            continue
        # Scale toward target_center_net, capped so predicted p999 stays <= max_p999_raw
        scale_ctr = target_center_net / ctr_net
        scale_p999 = (max_p999_raw - dark_pedestal) / p999_net
        scale = min(scale_ctr, scale_p999)
        if 1750.0 <= ctr_net <= 2350.0 and st["p999"] <= max_p999_raw and st["sat4090"] <= hot_px_tol:
            return exp_rb, st, ctr_net
        cand = round_clean_exposure_ms(exp_rb * max(0.25, min(4.0, scale)))
        if abs(cand - exp_rb) < 1.0:
            return exp_rb, st, ctr_net
        exp_try = cand

    frames, exp_rb, _ = grab_frames_clean(cam, exp_try, n_frames=1, flush_frames=2)
    arr = frames[0]
    st = fast_frame_stats(arr)
    zs = zone_9_means(arr)
    ctr_net = float(zs["center"]) - dark_pedestal
    if st["sat4090"] > hot_px_tol and exp_rb > 2.0:
        exp_rb = round_clean_exposure_ms(exp_rb * 0.75)
        frames, exp_rb, _ = grab_frames_clean(cam, exp_rb, n_frames=1, flush_frames=2)
        arr = frames[0]
        st = fast_frame_stats(arr)
        zs = zone_9_means(arr)
        ctr_net = float(zs["center"]) - dark_pedestal
    return exp_rb, st, ctr_net


def compute_folded_cell_and_qa(
    master: np.ndarray,
    label: str,
    exp_ms: float,
    stats: dict[str, Any],
    zones: dict[str, float],
    temp_c: float | None,
    out_jpg: pathlib.Path,
    ref_centers_img: np.ndarray | None = None,
    dark_pedestal: float = 95.0,
    pitch_nom: int = 9,
) -> dict[str, Any]:
    """Fold central micro-images (preferring M3 pinhole centers when available) and save QA JPG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, w = master.shape
    cy, cx = h // 2, w // 2
    net = np.maximum(master.astype(np.float32) - dark_pedestal, 0.0)

    sz = min(900, h, w)
    half_sz = sz // 2
    sub_net = net[cy - half_sz : cy + half_sz, cx - half_sz : cx + half_sz]
    ref_sub = (
        np.maximum(ref_centers_img[cy - half_sz : cy + half_sz, cx - half_sz : cx + half_sz].astype(np.float32) - dark_pedestal, 0.0)
        if ref_centers_img is not None
        else sub_net
    )
    kdil = max(5, pitch_nom - 2) | 1
    dil = cv2.dilate(ref_sub, np.ones((kdil, kdil), np.uint8))
    pks = np.argwhere((ref_sub == dil) & (ref_sub > np.percentile(ref_sub, 85)))
    half = pitch_nom // 2
    margin = half + 2
    pks = pks[(pks[:, 0] >= margin) & (pks[:, 0] < sz - margin) & (pks[:, 1] >= margin) & (pks[:, 1] < sz - margin)]

    csize = 2 * half + 1
    cell = np.zeros((csize, csize), dtype=np.float64)
    if len(pks) > 10:
        for py, px in pks:
            cell += sub_net[py - half : py + half + 1, px - half : px + half + 1]
        cell /= len(pks)

    left_m = float(cell[:, :half].mean())
    right_m = float(cell[:, half + 1 :].mean())
    top_m = float(cell[:half, :].mean())
    bot_m = float(cell[half + 1 :, :].mean())
    ctr_v = float(cell[half, half])
    corner_m = float(np.mean([cell[0, 0], cell[0, -1], cell[-1, 0], cell[-1, -1]]))
    edge_mid_m = float(np.mean([cell[0, half], cell[-1, half], cell[half, 0], cell[half, -1]]))
    row_mid = cell[half, :]

    cell_metrics = {
        "n_cells_folded": int(len(pks)),
        "used_external_centers": ref_centers_img is not None,
        "center_net_adu": round(ctr_v, 2),
        "edge_mid_net_adu": round(edge_mid_m, 2),
        "corner_net_adu": round(corner_m, 2),
        "edge_mid_over_center": round(edge_mid_m / max(ctr_v, 1e-6), 5),
        "corner_over_center": round(corner_m / max(ctr_v, 1e-6), 5),
        "row_mid_net_adu": [round(float(v), 2) for v in row_mid],
        "L_over_R": round(left_m / max(right_m, 1e-6), 4),
        "T_over_B": round(top_m / max(bot_m, 1e-6), 4),
        "folded_cell_net_adu": np.round(cell, 2).tolist(),
    }

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=120)
    full_s = cv2.resize(net, (467, 350), interpolation=cv2.INTER_AREA)
    im0 = axes[0].imshow(full_s, cmap="viridis", aspect="auto")
    axes[0].set_title(
        f"{label} | {exp_ms:.1f} ms | T={temp_c}C\n"
        f"ctr_net={zones['center'] - dark_pedestal:.0f} p999={stats['p999']} sat4090={stats['sat4090']}"
    )
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    pos_map = {
        "TL": (45, 45), "top": (233, 45), "TR": (420, 45),
        "left": (45, 175), "center": (233, 175), "right": (420, 175),
        "BL": (45, 305), "bottom": (233, 305), "BR": (420, 305),
    }
    for zk, (zx, zy) in pos_map.items():
        if zk in zones:
            axes[0].text(
                zx, zy, f"{zones[zk] - dark_pedestal:.0f}", color="white", ha="center", va="center",
                fontsize=8, fontweight="bold", bbox=dict(facecolor="black", alpha=0.45, pad=1.5, edgecolor="none"),
            )

    c90 = net[cy - 45 : cy + 45, cx - 45 : cx + 45]
    im1 = axes[1].imshow(c90, cmap="inferno", interpolation="nearest")
    axes[1].set_title("Center 90x90 Raw Micro-Images (Net ADU)")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(cell, cmap="inferno", interpolation="nearest")
    axes[2].set_title(
        f"Folded {csize}x{csize} (N={len(pks)})\n"
        f"crn/ctr={cell_metrics['corner_over_center']:.4f} | L/R={cell_metrics['L_over_R']:.2f}"
    )
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    for iy in range(csize):
        for ix in range(csize):
            axes[2].text(ix, iy, f"{cell[iy, ix]:.0f}", ha="center", va="center", color="cyan", fontsize=7)

    fig.tight_layout()
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_jpg, format="jpg", pil_kwargs={"quality": 88})
    plt.close(fig)
    return cell_metrics


def load_state(sess_dir: pathlib.Path) -> dict[str, Any]:
    p = sess_dir / "session_state.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"locked_exp_ms": {}, "captures": [], "darks": []}


def save_state_and_note(sess_dir: pathlib.Path, state: dict[str, Any], meta_header: dict[str, Any]) -> None:
    state["updated_local"] = local_now_str()
    state["meta"] = meta_header
    write_json_atomic(sess_dir / "session_state.json", state)

    lines = [
        f"# capture_note.txt - Experiment A: RGB Pure-Color White-Field ({sess_dir.name})",
        f"updated: {local_now_str()} (P16Gen2 local UTC+8)",
        f"camera: {meta_header.get('model')} (SN: {meta_header.get('sn')}, 9344x7000, Mono12 right-aligned uint16, reverse_xy=False)",
        f"settings: BlackLevel={meta_header.get('black_level')} (Off), Gain=0.0 dB (Off), ExposureAuto=Off, TriggerMode=Off",
        "lens: Nikon AF-S 70-200mm f/2.8E FL ED VR (locked F/2.8 wide open, VR unpowered) + black PLA front pupil cards",
        "light_source: MacBook IPS fullscreen pure primaries BLUE=#0000FF / GREEN=#00FF00 / RED=#FF0000 (True Tone/Night Shift/Auto-Brightness OFF)",
        f"motors_readonly: {json.dumps(meta_header.get('motors_readonly', {}), ensure_ascii=False)}",
        f"locked_exp_ms: {json.dumps(state.get('locked_exp_ms', {}), ensure_ascii=False)}",
        "captures:",
    ]
    for c in state.get("captures", []):
        st = c["master_stats"]
        cm = c["cell_metrics"]
        lines.append(
            f"  - {c['color']:5s} / {c['card']:10s} | exp={c['exp_ms_readback']:6.1f}ms | {c['n_frames']:2d}f | "
            f"T={c['temps_after'].get('sensor_temp_c')}C | ctr={c['zones_9']['center']:.1f} p999={st['p999']} "
            f"sat4090={st['sat4090']} flk={c['flicker_pct']:.2f}% | crn/ctr={cm['corner_over_center']:.4f} L/R={cm['L_over_R']:.2f}"
        )
    lines.append("darks:")
    for d in state.get("darks", []):
        st = d["master_stats"]
        lines.append(
            f"  - dark_{d['exp_tag']} | exp={d['exp_ms_readback']:6.1f}ms | {d['n_frames']:2d}f | "
            f"T={d['temps_after'].get('sensor_temp_c')}C | mean={st['mean']:.3f} p50={st['p50']} n_zero={st['n_zero']}"
        )
    dark_val = state["darks"][-1]["master_stats"]["mean"] if state.get("darks") else None
    write_capture_note(
        sess_dir / "capture_note.txt",
        session=sess_dir.name,
        camera_model=str(meta_header.get("model", "")),
        camera_sn=str(meta_header.get("sn", "")),
        pixel_format="Mono12",
        gain_db=0.0,
        black_level_sdk_units=float(meta_header.get("black_level", 80.0)),
        measured_dark_mean_dn=dark_val,
        lens_mla_moved="unchanged",
        extra_lines=lines,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Experiment A: RGB pure-color MacBook white-field + black pupil cards")
    parser.add_argument("--session-dir", type=str, required=True, help="Session directory on P16Gen2 (e.g. D:\\20261202\\expA_rgb_white_9x9)")
    parser.add_argument("--mode", type=str, required=True, choices=["probe", "capture", "dark"])
    parser.add_argument("--color", type=str, default="BLUE", choices=["BLUE", "GREEN", "RED", "WHITE", "BLACK"])
    parser.add_argument("--card", type=str, default="OPEN", help="Card label: OPEN, M3_ap18mm, M4_half_L, OPEN_end")
    parser.add_argument("--exp-ms", type=str, default="auto", help="'auto' (OPEN), 'locked' (reuse color's locked exp), or float ms")
    parser.add_argument("--exposures", type=str, default="auto", help="For --mode dark: 'auto' (all locked exps) or comma-separated ms list")
    parser.add_argument("--frames", type=int, default=0, help="Frames to capture (0 = auto default: 15 for M3, 10 for dark, 5 otherwise)")
    parser.add_argument("--init-ms", type=float, default=40.0, help="Initial probe ms for --exp-ms auto")
    parser.add_argument("--target-center-net", type=float, default=2050.0, help="Target OPEN macro center mean net ADU (~2300-2500 cell center)")
    parser.add_argument("--black-level", type=float, default=80.0)
    parser.add_argument("--dark-pedestal", type=float, default=95.0)
    parser.add_argument("--mla-pitch", type=int, default=9)
    parser.add_argument("--target-sn", type=str, default="CFR24070002")
    parser.add_argument("--force-ip", type=str, default="192.168.102.12")
    args = parser.parse_args()

    sess_dir = pathlib.Path(args.session_dir)
    sess_dir.mkdir(parents=True, exist_ok=True)
    state = load_state(sess_dir)

    # Prefer M3_ap18mm master for crisp center locking in QA display if one already exists
    ref_centers = None
    for cand in sorted(sess_dir.glob("*_M3_ap18mm_*/master_float32.npy")):
        ref_centers = np.load(cand)
        break

    motors = read_motors_readonly()
    dm, cam, dev_info = open_camera_auto(force_ip=args.force_ip, target_sn=args.target_sn or None)
    sn = str(dev_info.get("sn", "UNKNOWN"))
    model = str(dev_info.get("model_name", "MARS-6500"))
    meta_header = {
        "model": model,
        "sn": sn,
        "black_level": float(args.black_level),
        "gain_db": 0.0,
        "reverse_xy": False,
        "motors_readonly": motors.get("motors", {}),
    }

    try:
        configure_camera(cam, black_level=args.black_level)

        if args.mode == "dark":
            n_frames = args.frames if args.frames > 0 else 10
            if args.exposures.strip().lower() == "auto":
                exp_list = sorted({float(v) for v in state.get("locked_exp_ms", {}).values()})
                if not exp_list:
                    raise RuntimeError("No locked exposures found in session_state.json; pass --exposures e.g. '30,60,90'")
            else:
                exp_list = [float(x.strip()) for x in args.exposures.split(",") if x.strip()]

            for exp_ms in exp_list:
                t0 = local_now_str()
                temps_b = read_camera_temps(cam)
                frames, exp_rb, fmeta = grab_frames_clean(cam, exp_ms, n_frames=n_frames, flush_frames=2)
                temps_a = read_camera_temps(cam)
                exp_tag = f"{int(round(exp_rb)):04d}ms"
                sub_dir = sess_dir / f"DARK_{exp_tag}"
                sub_dir.mkdir(parents=True, exist_ok=True)

                acc = np.zeros_like(frames[0], dtype=np.float64)
                saved_frames = []
                n_zero_any = 0
                for fi, arr in enumerate(frames):
                    fpath = sub_dir / f"frame_{fi:02d}.tif"
                    nbytes, sha = write_tiff_u16_atomic(fpath, arr)
                    st = fast_frame_stats(arr)
                    n_zero_any += st["n_zero"]
                    acc += arr.astype(np.float64)
                    saved_frames.append({"file": fpath.name, "bytes": nbytes, "sha256": sha, **fmeta[fi], **st})

                master = (acc / len(frames)).astype(np.float32)
                np.save(sub_dir / "master_dark_float32.npy", master)
                st_m = fast_frame_stats(np.round(master).astype(np.uint16))
                zs = zone_9_means(master)
                rec = {
                    "exp_tag": exp_tag,
                    "exp_ms_target": exp_ms,
                    "exp_ms_readback": exp_rb,
                    "timestamp_local": t0,
                    "timestamp_utc": utc_now_iso(),
                    "n_frames": len(frames),
                    "temps_before": temps_b,
                    "temps_after": temps_a,
                    "n_zero_any_frame": n_zero_any,
                    "master_stats": st_m,
                    "zones_9": zs,
                    "frames": saved_frames,
                }
                write_json_atomic(sub_dir / "dark_meta.json", rec)
                state["darks"] = [d for d in state.get("darks", []) if d["exp_tag"] != exp_tag]
                state["darks"].append({k: v for k, v in rec.items() if k != "frames"})
                print(
                    f"[DARK] {exp_tag} ({len(frames)}f) | T={temps_a['sensor_temp_c']}C | "
                    f"mean={st_m['mean']:.3f} ctr={zs['center']:.2f} n_zero_any={n_zero_any}"
                )
            save_state_and_note(sess_dir, state, meta_header)
            return 0

        # Determine exposure for probe or capture
        exp_arg = args.exp_ms.strip().lower()
        if exp_arg == "auto":
            exp_ms, st_probe, ctr_net = auto_pick_open_exposure(
                cam,
                init_ms=args.init_ms,
                dark_pedestal=args.dark_pedestal,
                target_center_net=args.target_center_net,
            )
            print(f"[auto-exp] {args.color}/{args.card}: chosen={exp_ms:.1f} ms (ctr_net={ctr_net:.1f}, p999={st_probe['p999']}, sat4090={st_probe['sat4090']})")
        elif exp_arg == "locked":
            if args.color not in state.get("locked_exp_ms", {}):
                raise RuntimeError(f"No locked exposure for color {args.color} yet; capture OPEN with --exp-ms auto first.")
            exp_ms = float(state["locked_exp_ms"][args.color])
            print(f"[locked-exp] {args.color}/{args.card}: using {exp_ms:.1f} ms")
        else:
            exp_ms = float(exp_arg)

        if args.mode == "probe":
            frames, exp_rb, _ = grab_frames_clean(cam, exp_ms, n_frames=3, flush_frames=2)
            means = [float(f.mean()) for f in frames]
            flk_pct = round(100.0 * (max(means) - min(means)) / max(float(np.mean(means)) - args.dark_pedestal, 1.0), 3)
            arr = frames[0]
            st = fast_frame_stats(arr)
            zs = zone_9_means(arr)
            temps = read_camera_temps(cam)
            qa_path = sess_dir / f"probe_{args.color}_{args.card}_{int(round(exp_rb)):04d}ms.jpg"
            cm = compute_folded_cell_and_qa(
                arr.astype(np.float32), f"PROBE {args.color} {args.card}", exp_rb, st, zs,
                temps.get("sensor_temp_c"), qa_path, ref_centers_img=ref_centers,
                dark_pedestal=args.dark_pedestal, pitch_nom=args.mla_pitch,
            )
            print(json.dumps({
                "mode": "probe", "sn": sn, "color": args.color, "card": args.card, "exp_ms": exp_rb,
                "flicker_pct": flk_pct, "temps": temps, "motors": motors.get("motors"),
                "stats": st, "zones_9": zs,
                "cell_metrics": {k: v for k, v in cm.items() if k != "folded_cell_net_adu"},
                "qa_jpg": str(qa_path),
            }, indent=2, ensure_ascii=False))
            return 0

        # Formal capture
        if args.frames > 0:
            n_frames = args.frames
        else:
            n_frames = 15 if "M3" in args.card.upper() else 5

        t0 = local_now_str()
        temps_b = read_camera_temps(cam)
        frames, exp_rb, fmeta = grab_frames_clean(cam, exp_ms, n_frames=n_frames, flush_frames=2)
        temps_a = read_camera_temps(cam)

        exp_tag = f"{int(round(exp_rb)):04d}ms"
        sub_dir = sess_dir / f"{args.color}_{args.card}_{exp_tag}"
        sub_dir.mkdir(parents=True, exist_ok=True)

        acc = np.zeros_like(frames[0], dtype=np.float64)
        saved_frames = []
        frame_means = []
        for fi, arr in enumerate(frames):
            fpath = sub_dir / f"frame_{fi:02d}.tif"
            nbytes, sha = write_tiff_u16_atomic(fpath, arr)
            st = fast_frame_stats(arr)
            frame_means.append(float(st["mean"]))
            acc += arr.astype(np.float64)
            saved_frames.append({"file": fpath.name, "bytes": nbytes, "sha256": sha, **fmeta[fi], **st})

        flk_pct = round(100.0 * (max(frame_means) - min(frame_means)) / max(float(np.mean(frame_means)) - args.dark_pedestal, 1.0), 3)
        master = (acc / len(frames)).astype(np.float32)
        np.save(sub_dir / "master_float32.npy", master)
        st_m = fast_frame_stats(np.round(master).astype(np.uint16))
        zs = zone_9_means(master)
        qa_path = sess_dir / f"qa_{args.color}_{args.card}_{exp_tag}.jpg"
        cm = compute_folded_cell_and_qa(
            master, f"{args.color} {args.card}", exp_rb, st_m, zs,
            temps_a.get("sensor_temp_c"), qa_path, ref_centers_img=ref_centers,
            dark_pedestal=args.dark_pedestal, pitch_nom=args.mla_pitch,
        )

        # Lock this color's exposure when capturing OPEN
        if args.card.upper() == "OPEN":
            state.setdefault("locked_exp_ms", {})[args.color] = exp_rb

        rec = {
            "color": args.color,
            "card": args.card,
            "exp_tag": exp_tag,
            "exp_ms_target": exp_ms,
            "exp_ms_readback": exp_rb,
            "timestamp_local": t0,
            "timestamp_utc": utc_now_iso(),
            "camera_model": model,
            "camera_sn": sn,
            "pixel_format": "Mono12",
            "black_level": float(args.black_level),
            "gain_db": 0.0,
            "reverse_xy": False,
            "temps_before": temps_b,
            "temps_after": temps_a,
            "motors_readonly": motors.get("motors", {}),
            "n_frames": len(frames),
            "flicker_pct": flk_pct,
            "master_stats": st_m,
            "zones_9": zs,
            "cell_metrics": cm,
            "qa_jpg": qa_path.name,
            "frames": saved_frames,
        }
        write_json_atomic(sub_dir / "card_meta.json", rec)

        key = (args.color, args.card)
        state["captures"] = [c for c in state.get("captures", []) if (c["color"], c["card"]) != key]
        state["captures"].append({k: v for k, v in rec.items() if k != "frames"})
        save_state_and_note(sess_dir, state, meta_header)

        print(
            f"[SAVED] {args.color:5s} / {args.card:10s} @ {exp_rb:6.1f}ms ({len(frames):2d}f) | "
            f"T={temps_a['sensor_temp_c']}C | ctr_net={zs['center'] - args.dark_pedestal:.0f} "
            f"p999={st_m['p999']} sat4090={st_m['sat4090']} flk={flk_pct:.2f}% | "
            f"crn/ctr={cm['corner_over_center']:.4f} L/R={cm['L_over_R']:.2f}"
        )
        return 0
    finally:
        cam.close()


if __name__ == "__main__":
    raise SystemExit(main())
