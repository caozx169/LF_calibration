"""Regression tests for pitch-tolerant LiDAR extraction, streaming clean-frame ranging, and adaptive SE anchoring."""

from __future__ import annotations

import copy
import json
import math
import pathlib
import sys
import threading
import time
from typing import Any

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "scripts" / "tools"
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import anchor_b1_9x9_zero as anz  # noqa: E402
import b1_9x9_core as core  # noqa: E402
import b1_9x9_ranging_viewer as b1v  # noqa: E402
import lf_9x9_demo_viewer as demo  # noqa: E402
import lf_lidar_viewer as llv  # noqa: E402
from lf_common.camera import FrameResult, MockCameraBackend  # noqa: E402


def _make_cloud_patch(
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_m: float,
    *,
    nx: int = 16,
    ny: int = 16,
    n_frames: int = 3,
    apd_id: int = 2,
    z_jitter_m: float = 0.002,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs_l, ys_l, zs_l, apd_l, fi_l = [], [], [], [], []
    gx, gy = np.meshgrid(np.linspace(x_range[0], x_range[1], nx), np.linspace(y_range[0], y_range[1], ny))
    xv = gx.ravel()
    yv = gy.ravel()
    for fi in range(n_frames):
        zv = np.full_like(xv, float(z_m)) + rng.normal(0.0, z_jitter_m, size=xv.size)
        xs_l.append(np.round(xv * 1000.0).astype(np.int32))
        ys_l.append(np.round(yv * 1000.0).astype(np.int32))
        zs_l.append(np.round(zv * 1000.0).astype(np.int32))
        apd_l.append(np.full(xv.size, apd_id, dtype=np.uint8))
        fi_l.append(np.full(xv.size, fi, dtype=np.int16))
    return {
        "x_mm": np.concatenate(xs_l),
        "y_mm": np.concatenate(ys_l),
        "z_mm": np.concatenate(zs_l),
        "apd_id": np.concatenate(apd_l),
        "frame_idx": np.concatenate(fi_l),
    }


def _merge_clouds(*clouds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([c[k] for c in clouds]) for k in ("x_mm", "y_mm", "z_mm", "apd_id", "frame_idx")}


def _cloud_to_neuv_frames(cloud: dict[str, np.ndarray], n_frames: int = 3) -> list[bytes]:
    out: list[bytes] = []
    fi_arr = cloud["frame_idx"]
    for fi in range(n_frames):
        m = fi_arr == fi
        n = int(m.sum())
        arr = np.zeros(n, dtype=llv.NEUV_DTYPE)
        arr["x"] = cloud["x_mm"][m]
        arr["y"] = cloud["y_mm"][m]
        arr["z"] = cloud["z_mm"][m]
        arr["apd_id"] = cloud["apd_id"][m]
        out.append(arr.tobytes())
    return out


# =============================================================================
# 1. Pitch-Tolerant & Wall-Rejecting LiDAR Extractor Tests
# =============================================================================
def test_lidar_extractor_handles_pitched_98m_board_with_floor_mirror_and_backwall():
    """Real pitched 97.9 m board (y in [0.65, 1.85]) + glossy floor mirror below + 117 m backwall -> locks real board."""
    board = _make_cloud_patch((1.10, 2.30), (0.65, 1.85), 97.90, nx=14, ny=14, seed=1)
    # Glossy floor specular reflection directly beneath board at slightly longer path length (+4 cm)
    mirror = _make_cloud_patch((1.10, 2.30), (1.95, 2.40), 97.94, nx=14, ny=8, seed=2)
    # Corridor backwall at 117.0 m (2.3 m wide, y in [-0.48, 0.70])
    backwall = _make_cloud_patch((0.60, 2.90), (-0.48, 0.70), 117.00, nx=20, ny=12, seed=3)
    # Near-field corridor doorway wall at 28.6 m (2.4 m wide, floor-to-ceiling)
    doorway = _make_cloud_patch((-1.00, 1.40), (-0.80, 2.10), 28.60, nx=24, ny=24, seed=4)

    res = core.extract_b1_lidar_apd2(_merge_clouds(doorway, board, mirror, backwall))
    assert res["ok"] is True
    assert abs(res["z_apd2_m"] - 97.90) < 0.02, f"Locked mirror or wall instead of real board: {res}"
    # Top-to-bottom patch ordering must lock onto real board (y ~ 1.25 m), NOT floor mirror (y > 1.9 m)!
    assert res["board_xy_m"][1] < 1.65
    assert res["occluded"] is False


def test_lidar_extractor_rejects_empty_corridor_backwall_and_doorway():
    """Empty corridor containing ONLY 28.6 m doorway + 117.0 m backwall must return ok=False (0 false locks)."""
    doorway = _make_cloud_patch((-1.00, 1.40), (-0.80, 2.10), 28.60, nx=24, ny=24, seed=10)
    backwall = _make_cloud_patch((0.65, 2.95), (-0.48, 0.70), 117.00, nx=22, ny=12, seed=11)

    res = core.extract_b1_lidar_apd2(_merge_clouds(doorway, backwall))
    assert res["ok"] is False, f"False lock on empty corridor: {res}"


def test_lidar_extractor_accepts_free_standing_117m_board():
    """Real free-standing 1.2 m board at 117.1 m (empty air above top edge y=0.25 m) still passes."""
    board_far = _make_cloud_patch((1.45, 2.65), (0.25, 1.45), 117.14, nx=12, ny=12, seed=20)
    res = core.extract_b1_lidar_apd2(board_far)
    assert res["ok"] is True
    assert abs(res["z_apd2_m"] - 117.14) < 0.02
    assert res["wall_w_m"] <= 1.50


# =============================================================================
# 2. Synthetic 9x9 Light-Field Board 1 Generator for Streaming Gate Tests
# =============================================================================
def _make_synth_lattice_and_frame(
    *,
    nr: int = 120,
    nc: int = 160,
    pitch: float = 9.0,
    cx: float = 80.0,
    cy: float = 60.0,
    r_in: float = 24.0,
    disparity_px: float = -0.35,
    bright_adu: float = 2200.0,
    dark_adu: float = 220.0,
    veil_alpha: float = 0.0,
    saturate: bool = False,
    noise_sigma: float = 3.0,
    seed: int = 0,
) -> tuple[core.Lattice9x9, np.ndarray, np.ndarray, np.ndarray]:
    """Build a compact 9x9 synthetic raw Mono12 frame with exact disparity_px across all 49 views."""
    h_raw = int(nr * pitch + 24)
    w_raw = int(nc * pitch + 24)
    ys = np.arange(12.0, 12.0 + nr * pitch, pitch, dtype=np.float32)
    xs = np.arange(12.0, 12.0 + nc * pitch, pitch, dtype=np.float32)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    centers_yx = np.stack([gy, gx], axis=-1)
    lat = core.Lattice9x9(centers_yx, flip180=False)

    # Render each microlens pixel (du, dv) in [-4..+4] with exact shifted Board 1 target
    raw = np.full((h_raw, w_raw), 80.0 + dark_adu, dtype=np.float32)
    ml_y, ml_x = np.indices((nr, nc), dtype=np.float32)
    for dv in range(-4, 5):
        for du in range(-4, 5):
            # Mov(x + dx, y + dy) ~= Ref(x, y), dx = -disparity_px * du -> shifted center is (cx - D*du, cy - D*dv)
            sx = cx - disparity_px * du
            sy = cy - disparity_px * dv
            rr = np.hypot(ml_x - sx, ml_y - sy)
            ax = np.abs(ml_x - sx)
            ay = np.abs(ml_y - sy)
            in_cross = ((ax <= 0.16 * r_in) & (ay <= 0.56 * r_in)) | ((ay <= 0.16 * r_in) & (ax <= 0.56 * r_in))
            # Smooth anti-aliased circle edge (~1.0 px)
            edge = np.clip((r_in + 0.5 - rr), 0.0, 1.0)
            sig = dark_adu + (bright_adu - dark_adu) * edge * (~in_cross).astype(np.float32)
            if veil_alpha > 0.0:
                # Simulate passing pedestrian occluding left/middle strip of Board 1
                ped = (ml_x >= cx - 1.3 * r_in) & (ml_x <= cx + 0.6 * r_in)
                sig = np.where(ped, sig * (1.0 - veil_alpha) + 120.0 * veil_alpha, sig)
            py = np.round(gy + dv).astype(np.int32)
            px = np.round(gx + du).astype(np.int32)
            raw[py, px] = 80.0 + sig

    if noise_sigma > 0.0:
        rng = np.random.default_rng(seed)
        raw += rng.normal(0.0, noise_sigma, size=raw.shape).astype(np.float32)
    if saturate:
        py0, px0 = int(round(12.0 + cy * pitch)), int(round(12.0 + cx * pitch))
        raw[py0 - 15 : py0 + 15, px0 - 15 : px0 + 15] = 4095.0

    raw_u16 = np.clip(np.round(raw), 0, 4095).astype(np.uint16)
    dark_f32 = np.full((h_raw, w_raw), 80.0, dtype=np.float32)
    white_net = np.full((h_raw, w_raw), 2000.0, dtype=np.float32)
    return lat, raw_u16, dark_f32, white_net


def test_streaming_clean_frame_gate_skips_occlusion_and_saturation_and_upgrades_bootstrap():
    """Gate skips mid-burst occluded/saturated frames AND self-heals if initial frame was mildly veiled."""
    lat, fr_veiled, dark, white = _make_synth_lattice_and_frame(veil_alpha=0.22, seed=1)
    _, fr_clean1, _, _ = _make_synth_lattice_and_frame(veil_alpha=0.0, seed=2)
    _, fr_clean2, _, _ = _make_synth_lattice_and_frame(veil_alpha=0.0, seed=3)
    _, fr_heavy_occ, _, _ = _make_synth_lattice_and_frame(veil_alpha=0.85, seed=4)
    _, fr_sat, _, _ = _make_synth_lattice_and_frame(saturate=True, seed=5)

    gate = core.StreamingCleanFrameGate(lat, dark, white)
    # 1. Start on mildly veiled frame (still passes bootstrap)
    a0, _ = gate.evaluate(fr_veiled)
    assert a0 == "accept"
    # 2. Clean frame arrives with higher contrast -> self-healing bootstrap upgrade!
    a1, s1 = gate.evaluate(fr_clean1)
    assert a1 == "reset_accept" and s1 == "collecting"
    # 3. Clean frame -> accepted
    a2, s2 = gate.evaluate(fr_clean2)
    assert a2 == "accept" and s2 == "collecting"
    # 4. Pedestrian heavy occlusion -> skipped with waiting_clear
    a3, s3 = gate.evaluate(fr_heavy_occ)
    assert a3 == "skip" and s3 == "waiting_clear"
    # 5. Saturated frame -> skipped with saturated
    a4, s4 = gate.evaluate(fr_sat)
    assert a4 == "skip" and s4 == "saturated"


class _ScriptedCameraBackend(MockCameraBackend):
    """Deterministic frame-sequence mock camera backend for testing smart_steady streaming & cancel."""

    def __init__(self, frames: list[np.ndarray], frame_delay_s: float = 0.01):
        super().__init__(
            devices=[{"index": 1, "sn": b1v.CAM_SN, "model_name": "MARS-6500 (SCRIPTED)"}],
            pixel_format="Mono12",
            shape=frames[0].shape,
            frame_delay_s=frame_delay_s,
        )
        self._seq_frames = [np.asarray(f, dtype=np.uint16) for f in frames]
        self._idx = 0
        self._seq_lock = threading.Lock()

    def get_image(self, timeout_ms: int = 2000) -> FrameResult:
        time.sleep(self.frame_delay_s)
        with self._seq_lock:
            arr = self._seq_frames[min(self._idx, len(self._seq_frames) - 1)].copy()
            self._idx += 1
            fid = self._idx
        return FrameResult(
            data=arr,
            status=0,
            frame_id=fid,
            device_ticks=fid * 1000,
            host_monotonic_ns=time.monotonic_ns(),
            host_wall_s=time.time(),
            is_timeout=False,
            is_incomplete=False,
        )


class _ScriptedLidar:
    """Scripted LiDAR returning occluded/failed frames first, then clean frames."""

    def __init__(self, responses: list[dict[str, Any]], *, delay_s: float = 0.0, live_timestamps: bool = True):
        self._responses = list(responses)
        self._delay_s = float(delay_s)
        self._live_timestamps = bool(live_timestamps)
        self.calls = 0

    def status(self) -> dict[str, Any]:
        return {"connected": True, "scanning": True}

    def collect_frames(self, n_frames: int = 3, timeout: float = 12.0) -> dict[str, Any]:
        if self._delay_s > 0.0:
            time.sleep(self._delay_s)
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        out = copy.deepcopy(self._responses[idx])
        if self._live_timestamps and out.get("ok") and out.get("frames") and not out.get("_pin_timestamps"):
            now = time.time()
            nf = len(out["frames"])
            out["t_frames_unix"] = [now - 0.1 * (nf - 1 - i) for i in range(nf)]
        return out

    def shutdown(self) -> None:
        pass


def _make_blend_base_calib(u0: float = 80.0) -> dict[str, Any]:
    return {
        "estimator": "blend_fftbp_jf49",
        "blend_components": ["D_fft_bp_45v", "D_jf49"],
        "model_type": "linear_invz",
        "A_px_m": 38.4,
        "C_px": -0.75,
        "k_u_per_px": 0.0,
        "k_u2_per_px2": 0.0,
        "u0_px": u0,
        "exp_ms": 30,
        "all_estimators_lodo": {
            "D_fft_bp_45v": {
                "model_type": "linear_invz",
                "A_px_m": 38.4,
                "C_px": -0.75,
                "k_u_per_px": 0.0,
                "k_u2_per_px2": 0.0,
                "u0_px": u0,
            },
            "D_jf49": {
                "model_type": "linear_invz",
                "A_px_m": 38.4,
                "C_px": -0.75,
                "k_u_per_px": 0.0,
                "k_u2_per_px2": 0.0,
                "u0_px": u0,
            },
        },
    }


def test_smart_steady_skips_pedestrian_and_retries_lidar_with_strict_independence(tmp_path: pathlib.Path):
    """End-to-end smart_steady: skips mid-burst occluded LF frames, retries occluded LiDAR, and preserves strict LF/LiDAR independence."""
    lat, fr_clean, dark, white = _make_synth_lattice_and_frame(disparity_px=-0.345, seed=10)
    _, fr_occ, _, _ = _make_synth_lattice_and_frame(disparity_px=-0.345, veil_alpha=0.88, seed=11)
    _, fr_sat, _, _ = _make_synth_lattice_and_frame(disparity_px=-0.345, saturate=True, seed=12)

    centers_p = tmp_path / "centers.npy"
    white_p = tmp_path / "white.npy"
    dark_p = tmp_path / "master_dark_0030ms.npy"
    calib_p = tmp_path / "base_calib.json"
    np.save(centers_p, lat.centers_native.astype(np.float32))
    np.save(white_p, white)
    np.save(dark_p, dark)
    calib = _make_blend_base_calib(u0=80.0)
    calib["white_path"] = str(white_p)
    calib["centers_path"] = str(centers_p)
    calib["dark_path"] = str(dark_p)
    calib_p.write_text(json.dumps(calib), encoding="utf-8")

    # Sequence: 3 clean -> 4 occluded -> 2 saturated -> 15 clean (target_clean=6)
    seq = [fr_clean] * 3 + [fr_occ] * 4 + [fr_sat] * 2 + [fr_clean] * 20

    # Scripted LiDAR: attempt 1 occluded (pedestrian at 15 m), attempt 2 clean board at 95.00 m
    board_95 = _make_cloud_patch((1.0, 2.2), (0.4, 1.6), 95.00, nx=12, ny=12, seed=31)
    ped_fg = _make_cloud_patch((0.15, 0.35), (0.05, 0.30), 15.00, nx=10, ny=10, seed=32)
    lid_occ = {
        "ok": True,
        "frames": _cloud_to_neuv_frames(_merge_clouds(board_95, ped_fg)),
        "t_frames_unix": [1.0, 1.1, 1.2],
        "frame_seqs": [1, 2, 3],
        "frame_ids": [1, 2, 3],
    }
    lid_clean = {
        "ok": True,
        "frames": _cloud_to_neuv_frames(board_95),
        "t_frames_unix": [2.0, 2.1, 2.2],
        "frame_seqs": [4, 5, 6],
        "frame_ids": [4, 5, 6],
    }
    scripted_lid = _ScriptedLidar([lid_occ, lid_clean])

    app = b1v.B1RangingApp(
        out_dir=tmp_path / "run_smart",
        exp_ms=30,
        centers_path=centers_p,
        dark_dir=dark_p,
        white_path=white_p,
        calib_path=calib_p,
        default_mode="smart_steady",
        use_lidar=False,
        mock=True,
        backend_factory=lambda: _ScriptedCameraBackend(seq, frame_delay_s=0.01),
        shared_lidar=scripted_lid,  # type: ignore[arg-type]
    )
    try:
        # Wait until camera connects and delivers first frame
        t0 = time.monotonic()
        while not app.cam.status()["fresh"] and (time.monotonic() - t0) < 3.0:
            time.sleep(0.02)
        res = app.capture_and_measure(mode="smart_steady", target_clean_override=6, max_wait_s_override=15.0)
        assert res["ok"] is True, f"smart_steady failed: {res}"
        rec = res["record"]
        assert rec["capture_mode"] == "smart_steady"
        assert rec["n_lf_frames"] == 6
        assert rec["roi_sat_px"] == 0
        assert rec["occluded"] is False
        assert rec["ref_source"] == "lidar_apd2"
        assert abs(rec["z_ref_m"] - 95.00) < 0.03
        assert scripted_lid.calls >= 2  # proved LiDAR auto-retried past attempt 1 occlusion!
        assert rec["z_lf_m"] is not None and math.isfinite(rec["z_lf_m"])
        z_lf_with_lidar = rec["z_lf_m"]

        # Strict LF/LiDAR independence check: run again with LiDAR completely disabled -> z_lf_m identical!
        app.lidar = None
        res_no_lid = app.capture_and_measure(mode="smart_steady", target_clean_override=6, max_wait_s_override=15.0)
        assert res_no_lid["ok"] is True
        assert abs(res_no_lid["record"]["z_lf_m"] - z_lf_with_lidar) < 1e-3
        app.flush_disk_writes(timeout=10.0)
    finally:
        app.shutdown()


def test_smart_steady_cancel_leaves_zero_orphaned_records(tmp_path: pathlib.Path):
    """Cancelling a waiting smart_steady capture returns immediately with zero orphaned stations/records."""
    lat, fr_occ, dark, white = _make_synth_lattice_and_frame(veil_alpha=0.95, seed=21)
    centers_p, white_p, dark_p = tmp_path / "c.npy", tmp_path / "w.npy", tmp_path / "master_dark_0030ms.npy"
    np.save(centers_p, lat.centers_native.astype(np.float32))
    np.save(white_p, white)
    np.save(dark_p, dark)

    out_dir = tmp_path / "run_cancel"
    app = b1v.B1RangingApp(
        out_dir=out_dir,
        exp_ms=30,
        centers_path=centers_p,
        dark_dir=dark_p,
        white_path=white_p,
        use_lidar=False,
        mock=True,
        backend_factory=lambda: _ScriptedCameraBackend([fr_occ] * 200, frame_delay_s=0.02),
    )
    try:
        t0 = time.monotonic()
        while not app.cam.status()["fresh"] and (time.monotonic() - t0) < 3.0:
            time.sleep(0.02)
        box: dict[str, Any] = {}

        def _run():
            box["res"] = app.capture_and_measure(mode="smart_steady", target_clean_override=8, max_wait_s_override=20.0)

        th = threading.Thread(target=_run)
        th.start()
        # Wait until capture is busy, then cancel
        t1 = time.monotonic()
        while not app.busy and (time.monotonic() - t1) < 2.0:
            time.sleep(0.02)
        c_res = app.cancel_active_capture_shot()
        assert c_res["ok"] is True
        th.join(timeout=4.0)
        assert not th.is_alive()
        assert box["res"]["ok"] is False
        assert box["res"]["cancelled"] is True
        assert len(app.records) == 0
        assert not list(out_dir.glob("pos_*"))
    finally:
        app.shutdown()


# =============================================================================
# 3. Adaptive SE Zero-Point Anchoring & Same-Position Reuse Tests
# =============================================================================
def _make_anchor_shot(
    sid: str,
    z_m: float,
    shift_fft_mpx: float,
    shift_jf_mpx: float,
    base: dict[str, Any],
    *,
    occluded: bool = False,
    temp_c: float = 15.0,
) -> dict[str, Any]:
    u0 = float(base["u0_px"])
    m_f = base["all_estimators_lodo"]["D_fft_bp_45v"]
    m_j = base["all_estimators_lodo"]["D_jf49"]
    d_fft = m_f["A_px_m"] / z_m + m_f["C_px"] + shift_fft_mpx * 1e-3
    d_jf = m_j["A_px_m"] / z_m + m_j["C_px"] + shift_jf_mpx * 1e-3
    return {
        "id": sid,
        "capture_uuid": f"uuid-{sid}",
        "lf_ok": True,
        "z_ref_m": z_m,
        "ref_source": "lidar_apd2",
        "occluded": occluded,
        "roi_sat_px": 0,
        "sensor_temp_c": temp_c,
        "exp_ms": 30,
        "white_src": base.get("white_path", ""),
        "white_sha256": "wsha_const",
        "dark_src": base.get("dark_path", ""),
        "dark_sha256": "dsha_const",
        "centers_src": base.get("centers_path", ""),
        "centers_sha256": "csha_const",
        "circle": {"cx": u0 + 1.0, "cy": 60.0, "r_in": 24.0},
        "disparities": {"D_fft_bp_45v": round(d_fft, 6), "D_jf49": round(d_jf, 6)},
        "temporal": {"n_frames": 10, "n_clean_strict": 10, "degraded_gate": False},
        "lidar": {"ok": True, "plane_rms_mm": 5.0, "occluded": occluded, "z_apd2_m": z_m},
    }


def test_compute_anchored_calib_se_mode_converges_under_evening_turbulence():
    """Real evening corridor spread (std ~ 1.6 mpx, ptp ~ 4.4 mpx) fails legacy ptp<=3.0 but converges cleanly under SE <= 0.80 mpx."""
    base = _make_blend_base_calib(u0=512.0)
    # 6 shots around +6.0 mpx with realistic evening std ~ 1.65 mpx, ptp = 4.4 mpx -> SE = 1.65/sqrt(6) = 0.67 mpx!
    offsets = [3.8, 5.1, 6.0, 6.4, 7.2, 8.2]
    shots = [_make_anchor_shot(f"b_{i:02d}", 84.73, s, s + 0.5, base) for i, s in enumerate(offsets)]

    # Legacy default mode STILL strictly rejects std > 1.5 / ptp > 3.0 (100% backward compatibility)
    res_legacy = anz.compute_anchored_calib(base, shots, verify_asset_paths=False)
    assert res_legacy["ok"] is False and ("ptp=" in res_legacy["reason"] or "std=" in res_legacy["reason"])

    # Adaptive SE mode passes with SE <= 0.80 mpx while keeping all safety gates active
    res_se = anz.compute_anchored_calib(
        base, shots, max_se_mpx=0.80, max_std_mpx=3.5, max_ptp_mpx=12.0, verify_asset_paths=False
    )
    assert res_se["ok"] is True
    assert res_se["report"]["gates"]["convergence_mode"] == "se"
    for e in ("D_fft_bp_45v", "D_jf49"):
        assert res_se["report"]["gates"]["per_estimator"][e]["se_mpx"] <= 0.80
    assert abs(res_se["report"]["self_verify_mean_err_m"]) < 0.01

    # Hard safety gate: wrong TEC jump (+25 mpx) STILL fails in SE mode!
    bad_jump = [_make_anchor_shot(f"j_{i:02d}", 84.73, 25.0 + 0.1 * i, 25.0 + 0.1 * i, base) for i in range(5)]
    res_jump = anz.compute_anchored_calib(
        base, bad_jump, max_se_mpx=0.80, max_std_mpx=3.5, max_ptp_mpx=12.0, verify_asset_paths=False
    )
    assert res_jump["ok"] is False and "jump=" in res_jump["reason"]


def test_adaptive_anchor_worker_auto_retries_occluded_blocks_and_reuses_same_pos(tmp_path: pathlib.Path, monkeypatch):
    """Adaptive anchor worker skips occluded blocks without losing prior clean blocks, converges on SE<=0.80, and reuses <=5cm blocks."""
    lat, fr_clean, dark, white = _make_synth_lattice_and_frame(seed=40)
    centers_p, white_p, dark_p = tmp_path / "c.npy", tmp_path / "w.npy", tmp_path / "master_dark_0030ms.npy"
    np.save(centers_p, lat.centers_native.astype(np.float32))
    np.save(white_p, white)
    np.save(dark_p, dark)

    base = _make_blend_base_calib(u0=80.0)
    base["white_path"] = str(white_p)
    base["centers_path"] = str(centers_p)
    base["dark_path"] = str(dark_p)
    base_p = tmp_path / "base_calib.json"
    base_p.write_text(json.dumps(base), encoding="utf-8")

    app = b1v.B1RangingApp(
        out_dir=tmp_path / "run_adapt",
        exp_ms=30,
        centers_path=centers_p,
        dark_dir=dark_p,
        white_path=white_p,
        calib_path=base_p,
        use_lidar=False,
        mock=True,
        backend_factory=lambda: _ScriptedCameraBackend([fr_clean] * 10, frame_delay_s=0.01),
    )
    try:
        t0 = time.monotonic()
        while not app.cam.status()["fresh"] and (time.monotonic() - t0) < 3.0:
            time.sleep(0.02)

        # Build scripted block sequence with valid independent clean LiDAR + finite sensor_temp_c
        # (clean1, OCCLUDED skip, transient fail skip, clean2..clean7 -> SE <= 0.80)
        st0 = app.status()
        w_sha, d_sha, c_sha = st0["white_sha256"], st0["dark_sha256"], st0["centers_sha256"]
        app.lidar = _ScriptedLidar([])  # type: ignore[assignment]

        def _blk(idx: int, z: float, s_fft: float, s_jf: float, occ: bool = False) -> dict[str, Any]:
            r = _make_anchor_shot(f"anchor_{idx:03d}", z, s_fft, s_jf, base, occluded=occ)
            r["white_sha256"] = w_sha
            r["dark_sha256"] = d_sha
            r["centers_sha256"] = c_sha
            r["lidar_ref_valid"] = not occ
            return r

        script = [
            {"ok": True, "record": _blk(1, 90.00, 4.2, 4.5)},
            {"ok": True, "record": _blk(2, 90.00, 18.0, 19.0, occ=True)},  # occluded -> MUST skip!
            {"ok": False, "error": "等待清晰画面超时"},                     # transient fail -> MUST skip!
            {"ok": True, "record": _blk(3, 90.01, 7.6, 7.8)},
            {"ok": True, "record": _blk(4, 90.00, 4.8, 5.0)},
            {"ok": True, "record": _blk(5, 90.01, 7.3, 7.5)},
            {"ok": True, "record": _blk(6, 90.00, 5.9, 6.1)},
            {"ok": True, "record": _blk(7, 90.01, 6.0, 6.2)},
        ]
        call_i = {"n": 0}

        def _fake_cap(**kwargs):
            i = min(call_i["n"], len(script) - 1)
            call_i["n"] += 1
            return copy.deepcopy(script[i])

        monkeypatch.setattr(app, "capture_and_measure", _fake_cap)

        st_res = app.start_anchor_job(
            n_shots=4,
            mode="smart_steady",
            interval_s=0.0,
            manual_ref_m=None,
            adaptive=True,
            max_se_mpx=0.80,
            reuse_recent=True,
        )
        assert st_res["ok"] is True

        deadline = time.monotonic() + 10.0
        while app.is_anchor_job_running() and time.monotonic() < deadline:
            time.sleep(0.05)

        aj = app.status()["anchor_job"]
        assert aj["state"] == "ok", f"Adaptive anchor failed: {aj}"
        assert aj["skipped_blocks"] == 2
        assert aj["n_kept"] >= 4
        assert aj["reload_committed"] is True
        assert max(aj["se_mpx"].values()) <= 0.80

        # Run a second adaptive anchor at the SAME LiDAR position (90.01 m <= 5 cm) & matching temperature/delta
        # -> MUST collect >= 2 live blocks first AND reuse 2 compatible prior blocks!
        script2 = [
            {"ok": True, "record": _blk(10, 90.01, 6.0, 6.2)},
            {"ok": True, "record": _blk(11, 90.00, 5.9, 6.1)},
            {"ok": True, "record": _blk(12, 90.01, 6.1, 6.3)},
        ]
        call_i2 = {"n": 0}

        def _fake_cap2(**kwargs):
            i = min(call_i2["n"], len(script2) - 1)
            call_i2["n"] += 1
            return copy.deepcopy(script2[i])

        monkeypatch.setattr(app, "capture_and_measure", _fake_cap2)
        st_res2 = app.start_anchor_job(
            n_shots=4,
            mode="smart_steady",
            interval_s=0.0,
            manual_ref_m=None,
            adaptive=True,
            max_se_mpx=0.80,
            reuse_recent=True,
        )
        assert st_res2["ok"] is True
        deadline = time.monotonic() + 10.0
        while app.is_anchor_job_running() and time.monotonic() < deadline:
            time.sleep(0.05)
        aj2 = app.status()["anchor_job"]
        assert aj2["state"] == "ok", f"Reuse anchor failed: {aj2}"
        assert aj2["reused_blocks"] == 2
        assert call_i2["n"] >= 2  # always acquired >= 2 live blocks!
    finally:
        app.shutdown()


def test_demo_viewer_ui_and_cancel_endpoint_smoke(tmp_path: pathlib.Path):
    """Verify lf_9x9_demo_viewer exposes smart_steady default, cancel button/route, and adaptive anchor route."""
    assert 'value="smart_steady"' in demo.HTML_PAGE
    assert 'id="btnCancelR"' in demo.HTML_PAGE
    assert "/api/ranging/cancel_capture" in demo.HTML_PAGE
    assert "adaptive:true" in demo.HTML_PAGE
    assert "mode:$('modeSelR').value||'smart_steady'" in demo.HTML_PAGE
    assert 'value="smart_steady"' in b1v.HTML_PAGE

    app = demo.UnifiedDemoApp(
        out_dir=tmp_path / "demo_out",
        ranging_mode="smart_steady",
        use_lidar=False,
        disable_depth_gpu=True,
        mock=True,
    )
    try:
        st = app.status()
        assert st["ranging"]["default_mode"] == "smart_steady"
        assert "cap_skipped" in st["ranging"]
        assert "cap_state" in st["ranging"]
        c_idle = app.ranging.cancel_active_capture_shot()
        assert c_idle["ok"] is False
    finally:
        app.shutdown()


# =============================================================================
# 5. Adversarial Regression Tests (6.2 sol Review Fixes)
# =============================================================================

def test_grab_filtered_burst_cancel_and_deadline_during_final_frame_accept_fn():
    """Blocking-1: setting cancel_event or passing deadline INSIDE final-frame accept_fn must abort, never succeed."""
    from lf_common.camera import CameraStreamWorker

    fr = np.full((64, 64), 1000, dtype=np.uint16)
    worker = CameraStreamWorker(
        backend_factory=lambda: _ScriptedCameraBackend([fr] * 20, frame_delay_s=0.01),
        auto_start=True,
        poll_temps=False,
    )
    try:
        t0 = time.monotonic()
        while (not worker.connected or worker.raw_frame_seq < 1) and (time.monotonic() - t0) < 3.0:
            time.sleep(0.01)

        # Case A: cancel_event set during final (3rd) frame accept_fn -> MUST fail as cancelled
        ev_c = threading.Event()
        calls_a = {"n": 0}

        def _accept_cancel_last(_arr, _ts):
            calls_a["n"] += 1
            if calls_a["n"] >= 3:
                ev_c.set()
            return "accept", "collecting"

        r_c = worker.grab_filtered_burst(target_n=3, accept_fn=_accept_cancel_last, timeout=5.0, min_interval_s=0.0, cancel_event=ev_c)
        assert r_c["ok"] is False
        assert r_c["cancelled"] is True

        # Case B: deadline expires during final (2nd) frame accept_fn -> MUST fail as timeout
        calls_b = {"n": 0}

        def _accept_expire_last(_arr, _ts):
            calls_b["n"] += 1
            if calls_b["n"] >= 2:
                time.sleep(2.15)  # total_timeout clamped >= 2.0 s
            return "accept", "collecting"

        r_t = worker.grab_filtered_burst(target_n=2, accept_fn=_accept_expire_last, timeout=2.0, min_interval_s=0.0)
        assert r_t["ok"] is False
        assert r_t["cancel_reason"] in ("timeout", "deadline_exceeded")
    finally:
        worker.shutdown()


def test_cancel_after_lf_while_lidar_running_never_commits_and_late_cancel_returns_409(tmp_path: pathlib.Path, monkeypatch):
    """Blocking-1: cancelling after LF completes while LiDAR is still running aborts cleanly; late cancel during commit returns 409."""
    import urllib.error
    import urllib.request

    lat, fr_clean, dark, white = _make_synth_lattice_and_frame(disparity_px=-0.345, seed=70)
    centers_p, white_p, dark_p = tmp_path / "c.npy", tmp_path / "w.npy", tmp_path / "master_dark_0030ms.npy"
    calib_p = tmp_path / "cal.json"
    np.save(centers_p, lat.centers_native.astype(np.float32))
    np.save(white_p, white)
    np.save(dark_p, dark)
    cal = _make_blend_base_calib(u0=80.0)
    cal.update({"white_path": str(white_p), "centers_path": str(centers_p), "dark_path": str(dark_p)})
    calib_p.write_text(json.dumps(cal), encoding="utf-8")

    board_95 = _make_cloud_patch((1.0, 2.2), (0.4, 1.6), 95.00, nx=12, ny=12, seed=71)
    lid_slow = _ScriptedLidar(
        [{
            "ok": True,
            "frames": _cloud_to_neuv_frames(board_95),
            "t_frames_unix": [],
            "frame_seqs": [1, 2, 3],
            "frame_ids": [1, 2, 3],
        }],
        delay_s=0.8,
        live_timestamps=True,
    )
    out_dir = tmp_path / "run_race"
    app = b1v.B1RangingApp(
        out_dir=out_dir,
        exp_ms=30,
        centers_path=centers_p,
        dark_dir=dark_p,
        white_path=white_p,
        calib_path=calib_p,
        default_mode="smart_steady",
        use_lidar=False,
        mock=True,
        backend_factory=lambda: _ScriptedCameraBackend([fr_clean] * 30, frame_delay_s=0.01),
        shared_lidar=lid_slow,  # type: ignore[arg-type]
    )
    srv = b1v.create_http_server(app, "127.0.0.1", 0)
    th_srv = threading.Thread(target=srv.serve_forever, daemon=True)
    th_srv.start()
    base_url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        t0 = time.monotonic()
        while not app.cam.status()["fresh"] and (time.monotonic() - t0) < 3.0:
            time.sleep(0.01)

        # Case A: Deterministically block LiDAR inside collect_frames AFTER LF completes, then cancel -> MUST abort with 0 commits!
        lid_entered = threading.Event()
        lid_release = threading.Event()
        orig_collect = lid_slow.collect_frames

        def _gated_collect(n_frames: int = 3, timeout: float = 12.0):
            lid_entered.set()
            lid_release.wait(timeout=5.0)
            return orig_collect(n_frames=n_frames, timeout=timeout)

        monkeypatch.setattr(lid_slow, "collect_frames", _gated_collect)
        lid_slow._delay_s = 0.0
        box_a: dict[str, Any] = {}
        th_a = threading.Thread(
            target=lambda: box_a.update(app.capture_and_measure(mode="smart_steady", target_clean_override=4, max_wait_s_override=15.0))
        )
        th_a.start()
        assert lid_entered.wait(timeout=4.0), "LiDAR collector never entered"
        # Wait until LF finished its 4 clean frames (cap_tot drops back to 0 when camera burst completes)
        t_wait_lf = time.monotonic()
        while (time.monotonic() - t_wait_lf) < 4.0:
            if app.cam.capture_stream_info()["tot"] == 0 and (time.monotonic() - t_wait_lf) > 0.7:
                break
            time.sleep(0.03)
        c_res = app.cancel_active_capture_shot()
        assert c_res["ok"] is True, f"Cancel while LiDAR waiting failed: {c_res}"
        lid_release.set()
        th_a.join(timeout=6.0)
        assert not th_a.is_alive()
        assert box_a["ok"] is False and box_a.get("cancelled") is True
        app.flush_disk_writes(timeout=5.0)
        assert len(app.records) == 0
        assert not list(out_dir.glob("pos_*"))

        # Case B: Cancel DURING commit phase MUST return HTTP 409 (never ok=True while station commits)
        monkeypatch.setattr(lid_slow, "collect_frames", orig_collect)
        lid_slow._delay_s = 0.02
        orig_enqueue = app._disk_writer.enqueue
        entered_commit = threading.Event()
        release_commit = threading.Event()

        def _slow_enqueue(job):
            entered_commit.set()
            release_commit.wait(timeout=4.0)
            return orig_enqueue(job)

        monkeypatch.setattr(app._disk_writer, "enqueue", _slow_enqueue)
        box_b: dict[str, Any] = {}
        th_b = threading.Thread(
            target=lambda: box_b.update(app.capture_and_measure(mode="smart_steady", target_clean_override=4, max_wait_s_override=15.0))
        )
        th_b.start()
        assert entered_commit.wait(timeout=8.0), "capture never reached commit phase"
        req = urllib.request.Request(
            f"{base_url}/api/capture_cancel",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=5)
        assert exc_info.value.code == 409
        release_commit.set()
        th_b.join(timeout=6.0)
        assert box_b["ok"] is True
        app.flush_disk_writes(timeout=5.0)
        assert len(app.records) == 1
    finally:
        srv.shutdown()
        th_srv.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_lidar_desync_single_frame_and_dirty_fallback_invalidated_preserving_lf(tmp_path: pathlib.Path):
    """Blocking-2: disjoint-time LiDAR, 1-frame LiDAR support, and dirty fallback must invalidate z_ref while keeping z_lf_m."""
    lat, fr_clean, dark, white = _make_synth_lattice_and_frame(disparity_px=-0.345, seed=80)
    centers_p, white_p, dark_p = tmp_path / "c.npy", tmp_path / "w.npy", tmp_path / "master_dark_0030ms.npy"
    calib_p = tmp_path / "cal.json"
    np.save(centers_p, lat.centers_native.astype(np.float32))
    np.save(white_p, white)
    np.save(dark_p, dark)
    cal = _make_blend_base_calib(u0=80.0)
    cal.update({"white_path": str(white_p), "centers_path": str(centers_p), "dark_path": str(dark_p)})
    calib_p.write_text(json.dumps(cal), encoding="utf-8")

    board_95 = _make_cloud_patch((1.0, 2.2), (0.4, 1.6), 95.00, nx=12, ny=12, seed=81)

    # Sub-check 1: single-frame support in a 3-frame burst -> frame_spread_mm is None, n_valid_frames == 1
    one_frame_cloud = _make_cloud_patch((1.0, 2.2), (0.4, 1.6), 95.00, nx=12, ny=12, n_frames=1, seed=82)
    one_frame_cloud["frame_timestamps"] = np.array([100.0, 100.1, 100.2], dtype=np.float64)
    ext_1f = core.extract_b1_lidar_apd2(one_frame_cloud)
    assert ext_1f["ok"] is True
    assert ext_1f["n_valid_frames"] == 1
    assert ext_1f["frame_spread_mm"] is None

    # Sub-check 2: LiDAR timestamps stale by 20 s relative to LF -> z_lf_m kept, z_ref_m invalidated, status_tag='雷达失配'
    stale_t = time.time() - 25.0
    lid_stale = _ScriptedLidar(
        [{
            "ok": True,
            "frames": _cloud_to_neuv_frames(board_95),
            "t_frames_unix": [stale_t - 0.2, stale_t - 0.1, stale_t],
            "frame_seqs": [1, 2, 3],
            "frame_ids": [1, 2, 3],
            "_pin_timestamps": True,
        }],
        live_timestamps=False,
    )
    app = b1v.B1RangingApp(
        out_dir=tmp_path / "run_desync",
        exp_ms=30,
        centers_path=centers_p,
        dark_dir=dark_p,
        white_path=white_p,
        calib_path=calib_p,
        default_mode="smart_steady",
        use_lidar=False,
        mock=True,
        backend_factory=lambda: _ScriptedCameraBackend([fr_clean] * 30, frame_delay_s=0.01),
        shared_lidar=lid_stale,  # type: ignore[arg-type]
    )
    try:
        t0 = time.monotonic()
        while not app.cam.status()["fresh"] and (time.monotonic() - t0) < 3.0:
            time.sleep(0.01)
        r_stale = app.capture_and_measure(mode="smart_steady", target_clean_override=4, max_wait_s_override=8.0)
        assert r_stale["ok"] is True
        rec_s = r_stale["record"]
        assert rec_s["z_lf_m"] is not None and math.isfinite(rec_s["z_lf_m"])
        assert rec_s["z_ref_m"] is None
        assert rec_s["error_m"] is None
        assert rec_s["ref_source"] == "none"
        assert rec_s["lidar_ref_valid"] is False
        assert "lidar_time_desync" in rec_s["lidar_ref_reason"]
        assert rec_s["status_tag"] == "雷达失配"

        # Sub-check 3: 1-frame valid LiDAR in 3-frame burst -> rejected as insufficient_frames (never clean!)
        empty_arr = np.zeros(0, dtype=llv.NEUV_DTYPE).tobytes()
        f1 = _cloud_to_neuv_frames(_make_cloud_patch((1.0, 2.2), (0.4, 1.6), 95.00, nx=12, ny=12, n_frames=1, seed=83))[0]
        app.lidar = _ScriptedLidar(
            [{
                "ok": True,
                "frames": [f1, empty_arr, empty_arr],
                "t_frames_unix": [],
                "frame_seqs": [1, 2, 3],
                "frame_ids": [1, 2, 3],
            }],
            live_timestamps=True,
        )  # type: ignore[assignment]
        r_1f = app.capture_and_measure(mode="smart_steady", target_clean_override=4, max_wait_s_override=8.0)
        assert r_1f["ok"] is True
        rec_1f = r_1f["record"]
        assert rec_1f["z_lf_m"] is not None
        assert rec_1f["z_ref_m"] is None
        assert rec_1f["lidar_ref_valid"] is False
        assert "lidar_insufficient_frames" in rec_1f["lidar_ref_reason"]
        app.flush_disk_writes(timeout=5.0)
    finally:
        app.shutdown()


def test_lidar_extractor_flags_competing_planes_mirror_under_sparse_board_and_pitch_comp():
    """Major-2: competing 29 m lintel vs 105 m board, sparse-board floor mirror, and explicit pitch_deg compensation."""
    # 1. Competing 29 m (1.10 m wide) foreground panel vs 105 m real board -> explicitly flagged ambiguous
    lintel_29 = _make_cloud_patch((-0.55, 0.55), (-0.15, 0.75), 29.00, nx=10, ny=9, seed=91)
    board_105 = _make_cloud_patch((0.90, 2.10), (0.50, 1.70), 105.00, nx=10, ny=10, seed=92)
    res_comp = core.extract_b1_lidar_apd2(_merge_clouds(lintel_29, board_105))
    assert res_comp["ok"] is True
    assert res_comp["ambiguous"] is True
    assert "multiple_board_candidates" in res_comp["ambiguous_reason"]
    assert res_comp["n_candidates"] == 2
    assert any(abs(z - 29.0) < 0.2 for z in res_comp["candidate_z_m"])
    assert any(abs(z - 105.0) < 0.2 for z in res_comp["candidate_z_m"])

    # 2. Sparse direct board (12 pts at y=0.2..0.7) + dense same-depth floor mirror (y=1.55..2.35) -> flagged possible_mirror_reflection
    sparse_board = _make_cloud_patch((1.10, 1.90), (0.20, 0.70), 96.00, nx=2, ny=2, n_frames=3, seed=93)
    dense_mirror = _make_cloud_patch((1.05, 2.05), (1.55, 2.35), 96.02, nx=10, ny=10, n_frames=3, seed=94)
    res_mir = core.extract_b1_lidar_apd2(_merge_clouds(sparse_board, dense_mirror))
    assert res_mir["ambiguous"] is True
    assert res_mir["ambiguous_reason"] == "possible_mirror_reflection"

    # 3. +-1.5 deg rig pitch at 100 m (shifts board by +-2.62 m vertically): pitch_deg compensates cleanly!
    for pitch in (-1.5, +1.5):
        dy = 100.0 * math.tan(math.radians(pitch))
        board_p = _make_cloud_patch((1.0, 2.2), (0.3 + dy, 1.5 + dy), 100.00, nx=12, ny=12, seed=95)
        res_p = core.extract_b1_lidar_apd2(board_p, pitch_deg=pitch)
        assert res_p["ok"] is True and res_p["ambiguous"] is False
        assert abs(res_p["z_apd2_m"] - 100.0) < 0.03


def test_anchor_reuse_disabled_without_lidar_or_temp_and_solver_entry_guards(tmp_path: pathlib.Path, monkeypatch):
    """Major-1: solver rejects duplicate capture_uuid & already-anchored base; viewer disables reuse without LiDAR+temp or on delta bias."""
    base = _make_blend_base_calib(u0=80.0)

    # 1. Direct solver rejects duplicate capture_uuid across different station IDs
    s1 = _make_anchor_shot("pos_001", 90.0, 6.0, 6.0, base)
    s2 = _make_anchor_shot("pos_002", 90.0, 6.1, 6.1, base)
    s3 = _make_anchor_shot("pos_003", 90.0, 5.9, 5.9, base)
    s1["capture_uuid"] = s2["capture_uuid"] = s3["capture_uuid"] = "same-uuid-123"
    r_dup_u = anz.compute_anchored_calib(base, [s1, s2, s3], base_calib_path="b.json", base_calib_sha256="a" * 64, verify_asset_paths=False)
    assert r_dup_u["ok"] is False and "duplicate_capture_uuids" in r_dup_u["reason"]

    # 2. Direct solver rejects already-anchored base_calib
    anchored_base = copy.deepcopy(base)
    anchored_base["zero_anchor"] = {"z_anchor_mean_m": 90.0}
    s_ok = [_make_anchor_shot(f"pos_{i:03d}", 90.0, 6.0, 6.0, base) for i in range(1, 5)]
    r_chain = anz.compute_anchored_calib(anchored_base, s_ok, base_calib_path="b.json", base_calib_sha256="a" * 64, verify_asset_paths=False)
    assert r_chain["ok"] is False and r_chain["reason"] == "base_calib_already_anchored"

    # 3. Manual distance (no LiDAR, no temp) MUST NOT reuse cached +8.7 mpx blocks into +6.0 mpx live session!
    lat, fr_clean, dark, white = _make_synth_lattice_and_frame(seed=96)
    centers_p, white_p, dark_p = tmp_path / "c.npy", tmp_path / "w.npy", tmp_path / "master_dark_0030ms.npy"
    np.save(centers_p, lat.centers_native.astype(np.float32))
    np.save(white_p, white)
    np.save(dark_p, dark)
    base.update({"white_path": str(white_p), "centers_path": str(centers_p), "dark_path": str(dark_p)})
    base_p = tmp_path / "base_calib.json"
    base_p.write_text(json.dumps(base), encoding="utf-8")

    app = b1v.B1RangingApp(
        out_dir=tmp_path / "run_noreuse",
        exp_ms=30,
        centers_path=centers_p,
        dark_dir=dark_p,
        white_path=white_p,
        calib_path=base_p,
        use_lidar=False,
        mock=True,
        backend_factory=lambda: _ScriptedCameraBackend([fr_clean] * 10, frame_delay_s=0.01),
    )
    try:
        t0 = time.monotonic()
        while not app.cam.status()["fresh"] and (time.monotonic() - t0) < 3.0:
            time.sleep(0.01)
        st0 = app.status()
        w_sha, d_sha, c_sha = st0["white_sha256"], st0["dark_sha256"], st0["centers_sha256"]

        def _blk_man(idx: int, d_mpx: float) -> dict[str, Any]:
            r = _make_anchor_shot(f"anchor_{idx:03d}", 90.0, d_mpx, d_mpx, base, temp_c=None)
            r["ref_source"] = "manual"
            r["lidar"] = {"ok": False, "occluded": False}
            r["white_sha256"], r["dark_sha256"], r["centers_sha256"] = w_sha, d_sha, c_sha
            return r

        # Session 1 at +8.7 mpx (manual, no temp)
        seq1 = [{"ok": True, "record": _blk_man(i, 8.7)} for i in range(1, 6)]
        c1 = {"n": 0}
        monkeypatch.setattr(app, "capture_and_measure", lambda **kw: copy.deepcopy(seq1[min(c1.setdefault("n", 0) or 0, 4) if False else (c1.__setitem__("n", c1["n"] + 1) or min(c1["n"] - 1, 4))]))
        r1 = app.start_anchor_job(n_shots=4, mode="smart_steady", interval_s=0.0, manual_ref_m=90.0, adaptive=True, max_se_mpx=0.80, reuse_recent=True)
        assert r1["ok"] is True
        dl = time.monotonic() + 8.0
        while app.is_anchor_job_running() and time.monotonic() < dl:
            time.sleep(0.03)
        assert app.status()["anchor_job"]["state"] == "ok"

        # Session 2 at +6.0 mpx (manual, no temp) -> MUST NOT reuse +8.7 mpx blocks!
        seq2 = [{"ok": True, "record": _blk_man(i, 6.0)} for i in range(10, 16)]
        c2 = {"n": 0}
        def _cap2(**kw):
            idx = min(c2["n"], len(seq2) - 1)
            c2["n"] += 1
            return copy.deepcopy(seq2[idx])
        monkeypatch.setattr(app, "capture_and_measure", _cap2)
        r2 = app.start_anchor_job(n_shots=4, mode="smart_steady", interval_s=0.0, manual_ref_m=90.0, adaptive=True, max_se_mpx=0.80, reuse_recent=True)
        assert r2["ok"] is True
        dl = time.monotonic() + 8.0
        while app.is_anchor_job_running() and time.monotonic() < dl:
            time.sleep(0.03)
        aj2 = app.status()["anchor_job"]
        assert aj2["state"] == "ok"
        assert aj2["reused_blocks"] == 0
        assert abs(aj2["delta_mpx"]["D_jf49"] - 6.0) < 0.05  # ZERO bias from old +8.7 mpx!
    finally:
        app.shutdown()


def test_unified_demo_viewer_strict_http_validation(tmp_path: pathlib.Path):
    """Minor-2: unified /api/ranging/anchor_start strictly rejects 'false' string, float n_shots, and numeric overflow with HTTP 400."""
    import urllib.error
    import urllib.request

    app = demo.UnifiedDemoApp(
        out_dir=tmp_path / "demo_http",
        ranging_mode="smart_steady",
        use_lidar=False,
        disable_depth_gpu=True,
        mock=True,
    )
    srv = demo.create_http_server(app, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base_url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        for bad_raw in (
            b'{"adaptive": "false"}',
            b'{"n_shots": 4.9}',
            b'{"manual_ref_m": 1e500}',
            ('{"manual_ref_m": ' + ("9" * 400) + "}").encode("ascii"),
        ):
            req = urllib.request.Request(
                f"{base_url}/api/ranging/anchor_start",
                data=bad_raw,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req, timeout=5)
            assert exc_info.value.code == 400, f"Expected 400 for {bad_raw!r}, got {exc_info.value.code}"
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_r2_cancel_a_never_kills_capture_b_and_empty_lf_gap_rejected(tmp_path: pathlib.Path, monkeypatch):
    """6.2 sol R2 Blocking regressions: (1) delayed cancel of A cannot cancel subsequent B; (2) LiDAR inside empty LF gap rejected."""
    # Sub-check 1: Point-set time association rejects LiDAR at 110 s inside empty LF gap [100.0, 100.2, 120.0, 120.2]
    gap_empty = b1v._lidar_to_lf_gap_s([110.0, 110.1, 110.2], [100.0, 100.2, 120.0, 120.2])
    assert gap_empty is not None and gap_empty >= 9.7
    # And if final-stage keep_indices dropped [0, 1], keeping only [2, 3] (120 s), LiDAR at 100 s is rejected!
    eff_ts = b1v._effective_lf_timestamps([100.0, 100.2, 120.0, 120.2], {"temporal": {"keep_indices": [2, 3]}})
    assert eff_ts == [120.0, 120.2]
    gap_post_filter = b1v._lidar_to_lf_gap_s([100.0, 100.1, 100.2], eff_ts)
    assert gap_post_filter is not None and gap_post_filter >= 19.7

    # Sub-check 2: End-to-end cancel A delayed inside cam.cancel_active_capture cannot leak into capture B!
    lat, fr_clean, dark, white = _make_synth_lattice_and_frame(disparity_px=-0.345, seed=101)
    _, fr_occ, _, _ = _make_synth_lattice_and_frame(disparity_px=-0.345, veil_alpha=0.95, seed=102)
    centers_p, white_p, dark_p = tmp_path / "c.npy", tmp_path / "w.npy", tmp_path / "master_dark_0030ms.npy"
    calib_p = tmp_path / "cal.json"
    np.save(centers_p, lat.centers_native.astype(np.float32))
    np.save(white_p, white)
    np.save(dark_p, dark)
    cal = _make_blend_base_calib(u0=80.0)
    cal.update({"white_path": str(white_p), "centers_path": str(centers_p), "dark_path": str(dark_p)})
    calib_p.write_text(json.dumps(cal), encoding="utf-8")

    state_cam = {"mode": "occ"}

    class _SwitchBackend(_ScriptedCameraBackend):
        def get_image(self, timeout_ms: int = 2000) -> FrameResult:
            time.sleep(0.01)
            with self._seq_lock:
                self._idx += 1
                fid = self._idx
            fr = fr_occ if state_cam["mode"] == "occ" else fr_clean
            return FrameResult(
                data=fr.copy(),
                status=0,
                frame_id=fid,
                device_ticks=fid * 1000,
                host_monotonic_ns=time.monotonic_ns(),
                host_wall_s=time.time(),
                is_timeout=False,
                is_incomplete=False,
            )

    app = b1v.B1RangingApp(
        out_dir=tmp_path / "run_ab",
        exp_ms=30,
        centers_path=centers_p,
        dark_dir=dark_p,
        white_path=white_p,
        calib_path=calib_p,
        default_mode="smart_steady",
        use_lidar=False,
        mock=True,
        backend_factory=lambda: _SwitchBackend([fr_occ]),
    )
    try:
        t0 = time.monotonic()
        while not app.cam.status()["fresh"] and (time.monotonic() - t0) < 3.0:
            time.sleep(0.01)

        # Pause inside cam.cancel_active_capture while cancel A holds _active_cap_lock:
        # Capture A must NOT finish releasing ownership or let B register before A's cancel completes!
        orig_cam_cancel = app.cam.cancel_active_capture
        cancel_in_cam = threading.Event()
        release_cam_cancel = threading.Event()

        def _slow_cam_cancel(reason: str = "cancelled"):
            if reason == "user_cancelled":
                cancel_in_cam.set()
                release_cam_cancel.wait(timeout=3.0)
            return orig_cam_cancel(reason=reason)

        monkeypatch.setattr(app.cam, "cancel_active_capture", _slow_cam_cancel)

        box_a: dict[str, Any] = {}
        th_a = threading.Thread(target=lambda: box_a.update(app.capture_and_measure(mode="smart_steady", target_clean_override=4, max_wait_s_override=15.0)))
        th_a.start()
        t1 = time.monotonic()
        while not app.busy and (time.monotonic() - t1) < 2.0:
            time.sleep(0.01)

        box_cancel: dict[str, Any] = {}
        th_c = threading.Thread(target=lambda: box_cancel.update(app.cancel_active_capture_shot()))
        th_c.start()
        assert cancel_in_cam.wait(timeout=2.0)
        time.sleep(0.15)  # Even after A's burst sees cap_ev, A MUST still be blocked from exiting until cancel releases _active_cap_lock!
        release_cam_cancel.set()
        th_c.join(timeout=3.0)
        th_a.join(timeout=4.0)
        assert box_cancel["ok"] is True
        assert box_a["ok"] is False and box_a.get("cancelled") is True

        # Now start Capture B immediately -> MUST succeed cleanly (never killed by A's cancel!)
        state_cam["mode"] = "clean"
        res_b = app.capture_and_measure(mode="smart_steady", target_clean_override=4, max_wait_s_override=15.0)
        assert res_b["ok"] is True, f"Capture B was wrongly cancelled: {res_b}"
        app.flush_disk_writes(timeout=5.0)
    finally:
        app.shutdown()


def test_r2_anchor_reuse_pairwise_span_and_turb_bench_ambiguous_lidar(tmp_path: pathlib.Path, monkeypatch):
    """6.2 sol R2 Major regressions: (1) pairwise z/temp span rejects median-masked reuse; (2) run_turb_bench rejects ambiguous LiDAR."""
    lat, fr_clean, dark, white = _make_synth_lattice_and_frame(disparity_px=-0.345, seed=105)
    centers_p, white_p, dark_p = tmp_path / "c.npy", tmp_path / "w.npy", tmp_path / "master_dark_0030ms.npy"
    np.save(centers_p, lat.centers_native.astype(np.float32))
    np.save(white_p, white)
    np.save(dark_p, dark)

    base = _make_blend_base_calib(u0=80.0)
    base.update({"white_path": str(white_p), "centers_path": str(centers_p), "dark_path": str(dark_p)})
    base_p = tmp_path / "base_calib.json"
    base_p.write_text(json.dumps(base), encoding="utf-8")

    # Competing 29 m lintel + 95 m board for run_turb_bench test
    lintel_29 = _make_cloud_patch((-0.55, 0.55), (-0.15, 0.75), 29.00, nx=10, ny=9, seed=106)
    board_95 = _make_cloud_patch((0.90, 2.10), (0.50, 1.70), 95.00, nx=10, ny=10, seed=107)
    amb_lid = _ScriptedLidar([{
        "ok": True,
        "frames": _cloud_to_neuv_frames(_merge_clouds(lintel_29, board_95)),
        "t_frames_unix": [],
        "frame_seqs": [1, 2, 3],
        "frame_ids": [1, 2, 3],
    }])

    app = b1v.B1RangingApp(
        out_dir=tmp_path / "run_r2_maj",
        exp_ms=30,
        centers_path=centers_p,
        dark_dir=dark_p,
        white_path=white_p,
        calib_path=base_p,
        use_lidar=False,
        mock=True,
        backend_factory=lambda: _ScriptedCameraBackend([fr_clean] * 30, frame_delay_s=0.01),
        shared_lidar=amb_lid,  # type: ignore[arg-type]
    )
    try:
        t0 = time.monotonic()
        while not app.cam.status()["fresh"] and (time.monotonic() - t0) < 3.0:
            time.sleep(0.01)

        # 1. run_turb_bench MUST reject ambiguous 29 m vs 95 m LiDAR (z_ref_m is None) while keeping z_lf_m!
        tb = app.run_turb_bench(n_frames=4, min_interval_s=0.02)
        assert tb["ok"] is True
        assert tb["z_ref_m"] is None
        assert tb["lidar"] is not None and tb["lidar"].get("ambiguous") is True
        assert tb["z_lf_m"] is not None and math.isfinite(tb["z_lf_m"])

        # 2. Pairwise span guard: old 89.970 m / 14.81 C vs live [89.960 m / 14.81 C, 90.040 m / 15.21 C] -> MUST NOT reuse!
        st0 = app.status()
        w_sha, d_sha, c_sha = st0["white_sha256"], st0["dark_sha256"], st0["centers_sha256"]

        def _blk(idx: int, z: float, t_c: float, d_mpx: float) -> dict[str, Any]:
            r = _make_anchor_shot(f"anchor_{idx:03d}", z, d_mpx, d_mpx, base, temp_c=t_c)
            r["white_sha256"], r["dark_sha256"], r["centers_sha256"] = w_sha, d_sha, c_sha
            r["lidar_ref_valid"] = True
            return r

        # Seed session 1 at 89.970 m / 14.81 C / +8.0 mpx
        seq1 = [{"ok": True, "record": _blk(i, 89.970, 14.81, 8.0)} for i in range(1, 6)]
        c1 = {"n": 0}
        def _cap1(**kw):
            idx = min(c1["n"], len(seq1) - 1)
            c1["n"] += 1
            return copy.deepcopy(seq1[idx])
        monkeypatch.setattr(app, "capture_and_measure", _cap1)
        assert app.start_anchor_job(n_shots=4, mode="smart_steady", interval_s=0.0, adaptive=True, max_se_mpx=0.80, reuse_recent=True)["ok"] is True
        dl = time.monotonic() + 8.0
        while app.is_anchor_job_running() and time.monotonic() < dl:
            time.sleep(0.03)
        assert app.status()["anchor_job"]["state"] == "ok"

        # Session 2 live blocks: 89.960/14.81, 90.040/15.21, 90.000/15.01, 90.000/15.01 (7 cm & 0.40 C spread -> reuse MUST be 0!)
        seq2 = [
            {"ok": True, "record": _blk(10, 89.960, 14.81, 6.4)},
            {"ok": True, "record": _blk(11, 90.040, 15.21, 6.4)},
            {"ok": True, "record": _blk(12, 90.000, 15.01, 6.4)},
            {"ok": True, "record": _blk(13, 90.000, 15.01, 6.4)},
        ]
        c2 = {"n": 0}
        def _cap2(**kw):
            idx = min(c2["n"], len(seq2) - 1)
            c2["n"] += 1
            return copy.deepcopy(seq2[idx])
        monkeypatch.setattr(app, "capture_and_measure", _cap2)
        assert app.start_anchor_job(n_shots=4, mode="smart_steady", interval_s=0.0, adaptive=True, max_se_mpx=0.80, reuse_recent=True)["ok"] is True
        dl = time.monotonic() + 8.0
        while app.is_anchor_job_running() and time.monotonic() < dl:
            time.sleep(0.03)
        aj2 = app.status()["anchor_job"]
        assert aj2["state"] == "ok"
        assert aj2["reused_blocks"] == 0
        assert abs(aj2["delta_mpx"]["D_jf49"] - 6.4) < 0.05

        # 3. 6.2 sol R3 counterexample: first 2 live blocks [90.000/15.00, 90.015/15.10] legitimately attach 1 reused block
        #    (90.000/15.00), then live block #3 drifts to 90.080/15.40 -> MUST evict reused block before final solve!
        app._recent_anchor_blocks.clear()
        seq3_seed = [{"ok": True, "record": _blk(20 + i, 90.000, 15.00, 7.0)} for i in range(4)]
        c3s = {"n": 0}
        def _cap3s(**kw):
            idx = min(c3s["n"], len(seq3_seed) - 1)
            c3s["n"] += 1
            return copy.deepcopy(seq3_seed[idx])
        monkeypatch.setattr(app, "capture_and_measure", _cap3s)
        assert app.start_anchor_job(n_shots=4, mode="smart_steady", interval_s=0.0, adaptive=True, max_se_mpx=0.80, reuse_recent=True)["ok"] is True
        dl = time.monotonic() + 8.0
        while app.is_anchor_job_running() and time.monotonic() < dl:
            time.sleep(0.03)
        assert app.status()["anchor_job"]["state"] == "ok"

        # Keep only 1 block in cache so n_shots=4 attaches 1 reused + 2 live = 3 < 4, forcing live block #3 (90.080/15.40)!
        while len(app._recent_anchor_blocks) > 1:
            app._recent_anchor_blocks.popleft()

        seq3 = [
            {"ok": True, "record": _blk(30, 90.000, 15.00, 6.8)},
            {"ok": True, "record": _blk(31, 90.015, 15.10, 7.2)},
            {"ok": True, "record": _blk(32, 90.080, 15.40, 6.8)},  # exceeds 0.05m / 0.30C span -> MUST evict reused!
            {"ok": True, "record": _blk(33, 90.020, 15.15, 6.8)},
            {"ok": True, "record": _blk(34, 90.025, 15.15, 6.8)},
        ]
        c3 = {"n": 0}
        def _cap3(**kw):
            idx = min(c3["n"], len(seq3) - 1)
            c3["n"] += 1
            return copy.deepcopy(seq3[idx])
        monkeypatch.setattr(app, "capture_and_measure", _cap3)
        assert app.start_anchor_job(n_shots=4, mode="smart_steady", interval_s=0.0, adaptive=True, max_se_mpx=0.80, reuse_recent=True)["ok"] is True
        dl = time.monotonic() + 8.0
        while app.is_anchor_job_running() and time.monotonic() < dl:
            time.sleep(0.03)
        aj3 = app.status()["anchor_job"]
        assert aj3["state"] == "ok", f"Session 3 failed: {aj3}"
        assert aj3["reused_blocks"] == 0, f"Stale reused block survived later live drift: {aj3}"
        assert c3["n"] >= 4  # evicted reused block so 4 live blocks were collected!
    finally:
        app.shutdown()
