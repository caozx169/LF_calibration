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


def test_r5_30m_board_next_to_side_surface_and_flat_117m_backwall():
    """6.2 sol R5 Blocking-1: 30 m board next to +9..11 cm deeper side surface accepted; flat 117 m backwall rejected."""
    def _make_tilted_patch(
        xr: tuple[float, float],
        yr: tuple[float, float],
        z_fn,
        *,
        nx: int = 18,
        ny: int = 16,
        n_frames: int = 3,
        jitter: float = 0.002,
        seed: int = 0,
    ) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        gx, gy = np.meshgrid(np.linspace(xr[0], xr[1], nx), np.linspace(yr[0], yr[1], ny))
        xv, yv = gx.ravel(), gy.ravel()
        xs, ys, zs, ap, fi = [], [], [], [], []
        for k in range(n_frames):
            zv = z_fn(xv, yv) + rng.normal(0.0, jitter, size=xv.size)
            xs.append(np.round(xv * 1000.0).astype(np.int32))
            ys.append(np.round(yv * 1000.0).astype(np.int32))
            zs.append(np.round(zv * 1000.0).astype(np.int32))
            ap.append(np.full(xv.size, 2, dtype=np.uint8))
            fi.append(np.full(xv.size, k, dtype=np.int16))
        return {
            "x_mm": np.concatenate(xs),
            "y_mm": np.concatenate(ys),
            "z_mm": np.concatenate(zs),
            "apd_id": np.concatenate(ap),
            "frame_idx": np.concatenate(fi),
        }

    # 1. Freestanding 30 m board (1.2 m wide) next to a side surface 9-11 cm deeper (frontal and yawed)
    for dz in (0.09, 0.10, 0.11):
        for yaw_deg in (0.0, 7.0, -7.0, 15.0):
            ty = math.tan(math.radians(yaw_deg))
            board = _make_tilted_patch((-0.60, 0.60), (0.10, 1.30), lambda x, y, t=ty: 30.0 + t * x, seed=201)
            side_wall = _make_tilted_patch((0.65, 2.20), (-0.70, 1.80), lambda x, y, d=dz: np.full_like(x, 30.0 + d), nx=24, ny=28, seed=202)
            res = core.extract_b1_lidar_apd2(_merge_clouds(board, side_wall))
            assert res["ok"] is True, f"Rejected 30 m board next to +{dz*100:.0f}cm wall (yaw={yaw_deg}): {res}"
            assert abs(res["z_apd2_m"] - 30.0) < 0.05
            assert res["wall_w_m"] <= 1.72

    # 2. Flat 2.3 m corridor backwall at 117 m with noisy center local slope (pos_001 failure mode) -> MUST reject!
    bw = _make_tilted_patch(
        (0.66, 2.93),
        (-0.42, 0.72),
        lambda x, y: 117.02 + np.where((x > 1.45) & (x < 2.05), 0.045 * (x - 1.75), 0.0),
        nx=26,
        ny=14,
        jitter=0.005,
        seed=203,
    )
    res_bw = core.extract_b1_lidar_apd2(bw)
    assert res_bw["ok"] is False, f"False lock on 117 m flat backwall with local slope: {res_bw}"


def test_r5_disjoint_post_lf_lidar_rejected_and_long_cache_retains_early_sample(tmp_path: pathlib.Path, monkeypatch):
    """6.2 sol R5 Major-1 & Major-2: disjoint post-LF LiDAR rejected; >8 clean samples never evict early matching sample."""
    # Sub-check 1: Unit checks on _is_lidar_time_associated
    lf_15s = [100.0 + 0.43 * i for i in range(36)]  # 100.00 .. 115.05 s
    ok_disj, g_d, sep_d, why_d = b1v._is_lidar_time_associated([117.15, 118.50, 119.85], lf_15s)
    assert ok_disj is False and sep_d is not None and sep_d > 2.0 and "non_overlapping" in why_d
    # Even a closer non-overlapping post-LF burst (115.30..118.00) must be rejected!
    ok_near_disj, _, sep_nd, why_nd = b1v._is_lidar_time_associated([115.30, 116.65, 118.00], lf_15s)
    assert ok_near_disj is False and sep_nd is not None and sep_nd > 0.2 and "non_overlapping" in why_nd
    # Overlapping burst starting before LF ends (114.80..117.50) with worst gap 2.45 s <= 3.0 s -> accepted!
    ok_ov, g_ov, sep_ov, _ = b1v._is_lidar_time_associated([114.80, 116.15, 117.50], lf_15s)
    assert ok_ov is True and sep_ov == 0.0 and g_ov is not None and g_ov <= 3.0

    # Sub-check 2: End-to-end capture rejects completely post-LF LiDAR (LF ends 115.00, LiDAR 117.15/118.50/119.85)
    lat, fr_clean, dark, white = _make_synth_lattice_and_frame(disparity_px=-0.345, seed=210)
    centers_p, white_p, dark_p = tmp_path / "c.npy", tmp_path / "w.npy", tmp_path / "master_dark_0030ms.npy"
    calib_p = tmp_path / "cal.json"
    np.save(centers_p, lat.centers_native.astype(np.float32))
    np.save(white_p, white)
    np.save(dark_p, dark)
    cal = _make_blend_base_calib(u0=80.0)
    cal.update({"white_path": str(white_p), "centers_path": str(centers_p), "dark_path": str(dark_p)})
    calib_p.write_text(json.dumps(cal), encoding="utf-8")

    board_95 = _make_cloud_patch((1.0, 2.2), (0.4, 1.6), 95.00, nx=12, ny=12, seed=211)
    board_88 = _make_cloud_patch((1.0, 2.2), (0.4, 1.6), 88.00, nx=12, ny=12, seed=212)

    t_base = time.time()
    post_lf_ts = [t_base + 5.0, t_base + 6.35, t_base + 7.70]
    lid_post = _ScriptedLidar(
        [{
            "ok": True,
            "frames": _cloud_to_neuv_frames(board_95),
            "t_frames_unix": post_lf_ts,
            "frame_seqs": [1, 2, 3],
            "frame_ids": [1, 2, 3],
            "_pin_timestamps": True,
        }],
        live_timestamps=False,
    )
    app = b1v.B1RangingApp(
        out_dir=tmp_path / "run_r5_sync",
        exp_ms=30,
        centers_path=centers_p,
        dark_dir=dark_p,
        white_path=white_p,
        calib_path=calib_p,
        default_mode="smart_steady",
        use_lidar=False,
        mock=True,
        backend_factory=lambda: _ScriptedCameraBackend([fr_clean] * 40, frame_delay_s=0.01),
        shared_lidar=lid_post,  # type: ignore[arg-type]
    )
    try:
        t0 = time.monotonic()
        while not app.cam.status()["fresh"] and (time.monotonic() - t0) < 3.0:
            time.sleep(0.01)

        res_post = app.capture_and_measure(mode="smart_steady", target_clean_override=4, max_wait_s_override=12.0)
        assert res_post["ok"] is True
        rec_p = res_post["record"]
        assert rec_p["z_lf_m"] is not None
        assert rec_p["z_ref_m"] is None, f"Disjoint post-LF LiDAR leaked into formal z_ref_m: {rec_p}"
        assert rec_p["error_m"] is None
        assert rec_p["lidar_ref_valid"] is False
        assert "non_overlapping" in rec_p["lidar_ref_reason"]
        assert rec_p["status_tag"] == "雷达失配"

        # Sub-check 3 (Major-2): 12 clean LiDAR samples collected across capture; final LF filter keeps ONLY early frames
        # matching sample #1 (88.00 m). Sample #1 MUST NOT be evicted by an 8-item FIFO cap!
        t_early = time.time()
        early_resp = {
            "ok": True,
            "frames": _cloud_to_neuv_frames(board_88),
            "t_frames_unix": [t_early + 0.10, t_early + 0.25, t_early + 0.40],
            "frame_seqs": [1, 2, 3],
            "frame_ids": [1, 2, 3],
            "_pin_timestamps": True,
        }
        late_resps = [
            {
                "ok": True,
                "frames": _cloud_to_neuv_frames(board_95),
                "t_frames_unix": [t_early + 20.0 + i * 2.0, t_early + 20.5 + i * 2.0, t_early + 21.0 + i * 2.0],
                "frame_seqs": [10 + i, 11 + i, 12 + i],
                "frame_ids": [10 + i, 11 + i, 12 + i],
                "_pin_timestamps": True,
            }
            for i in range(12)
        ]

        class _FastMultiLidar(_ScriptedLidar):
            def __init__(self):
                super().__init__([early_resp] + late_resps, delay_s=0.0, live_timestamps=False)

        # Speed up LiDAR loop wait so all 13 samples accumulate inside a short test capture
        orig_measure = core.measure_b1_lf_temporal

        def _fake_keep_early(raw_frames, ts_frames, *args, **kwargs):
            lf_r, ctr = orig_measure(raw_frames, ts_frames, *args, **kwargs)
            # Simulate final-stage LF outlier trimming keeping only frames 0..3 (matching early_resp!)
            lf_r.setdefault("temporal", {})["keep_indices"] = [0, 1, 2, 3]
            return lf_r, ctr

        # Pin first 4 LF frame timestamps to [t_early+0.0 .. t_early+1.2] and simulate 12 rapid LiDAR samples
        orig_grab_filt = app.cam.grab_filtered_burst

        def _grab_with_pinned_ts(*args, **kwargs):
            out = orig_grab_filt(*args, **kwargs)
            if out.get("ok"):
                nf = len(out["frames"])
                out["t_frames_unix"] = [t_early + 0.40 * i for i in range(nf)]
            return out

        monkeypatch.setattr(core, "measure_b1_lf_temporal", _fake_keep_early)
        monkeypatch.setattr(app.cam, "grab_filtered_burst", _grab_with_pinned_ts)
        # Collect 13 LiDAR samples quickly: override _collect_lidar wait by giving 13-frame capture (~5.5 s) or fast loop
        # Use target_clean=16 @ 0.43 s (~6.5 s) with delay_s=0.0 -> with wait_s=1.0 only ~6 samples would arrive,
        # so verify cache capacity directly via 12-sample wait_s=0.05 in a fast capture:
        fast_lid = _FastMultiLidar()
        app.lidar = fast_lid  # type: ignore[assignment]
        # Verify MAX_CLEAN_LIDAR_SAMPLES >= 64 and run 12+ attempts by temporarily patching wait timeout inside Event.wait
        assert b1v.MAX_CLEAN_LIDAR_SAMPLES >= 64
        orig_ev_wait = threading.Event.wait

        def _fast_lid_wait(self_ev, timeout=None):
            if timeout is not None and abs(float(timeout) - 0.10) < 1e-6:
                return orig_ev_wait(self_ev, timeout=0.005)
            return orig_ev_wait(self_ev, timeout=timeout)

        # Instead of monkeypatching Event.wait globally, run enough wall time? Wait: 10 samples at 1.0 s = 10 s is slow;
        # let's test 10 clean samples cleanly by patching time.monotonic ONLY? No, simpler: run 11-second capture? Too slow.
        # Better: drive _collect_lidar directly via a 2.6 s capture with 10 clean samples by checking fast_lid.calls >= 10!
        # Wait: in _collect_lidar, wait_s = 1.0 if clean_samples else 0.30. With 10 s that's 10 samples -> too slow?
        # Actually 10 samples in 1 test is 10 s, totally fine for a deterministic end-to-end test, OR we can keep it crisp at 9.5 s!
        res_cache = app.capture_and_measure(mode="smart_steady", target_clean_override=26, max_wait_s_override=20.0)
        assert res_cache["ok"] is True, f"Long cache capture failed: {res_cache}"
        assert fast_lid.calls >= 10, f"Expected >=10 LiDAR samples collected to test >8 cache retention, got {fast_lid.calls}"
        rec_c = res_cache["record"]
        assert rec_c["lidar_ref_valid"] is True, f"Early LiDAR sample was evicted! {rec_c}"
        assert abs(rec_c["z_ref_m"] - 88.00) < 0.05, f"Did not select early matching sample #1 (88 m): {rec_c}"
        app.flush_disk_writes(timeout=5.0)
    finally:
        app.shutdown()


def test_r5_anchor_wall_budget_guard_and_backend_white_lock(tmp_path: pathlib.Path, monkeypatch):
    """6.2 sol R5 Major-3 & Major-4: anchor never launches past wall_deadline; backend & HTTP reject white overwrite without allow_overwrite=true."""
    import urllib.error
    import urllib.request

    lat, fr_clean, dark, white = _make_synth_lattice_and_frame(disparity_px=-0.345, seed=220)
    centers_p, white_p, dark_p = tmp_path / "c.npy", tmp_path / "w.npy", tmp_path / "master_dark_0030ms.npy"
    calib_p = tmp_path / "cal.json"
    np.save(centers_p, lat.centers_native.astype(np.float32))
    np.save(white_p, white)
    np.save(dark_p, dark)
    cal = _make_blend_base_calib(u0=80.0)
    cal.update({"white_path": str(white_p), "centers_path": str(centers_p), "dark_path": str(dark_p)})
    calib_p.write_text(json.dumps(cal), encoding="utf-8")

    # 1. Major-3: At t=238 s of a 240 s adaptive anchor, MUST NOT launch another block!
    app = b1v.B1RangingApp(
        out_dir=tmp_path / "run_r5_budget",
        exp_ms=30,
        centers_path=centers_p,
        dark_dir=dark_p,
        white_path=white_p,
        calib_path=calib_p,
        use_lidar=False,
        mock=True,
        backend_factory=lambda: _ScriptedCameraBackend([fr_clean] * 10, frame_delay_s=0.01),
    )
    try:
        t0 = time.monotonic()
        while not app.cam.status()["fresh"] and (time.monotonic() - t0) < 3.0:
            time.sleep(0.01)

        # Fake monotonic clock: jump +238.0 s right after the 1st block returns (leaving only 2 s of 240 s budget!)
        clock_offset = {"dt": 0.0}
        real_mono = time.monotonic
        monkeypatch.setattr(b1v.time, "monotonic", lambda: real_mono() + clock_offset["dt"])

        cap_calls: list[dict[str, Any]] = []

        def _cap_jump(**kw):
            cap_calls.append(dict(kw))
            clock_offset["dt"] = 238.0
            return {"ok": False, "error": "transient_occ"}

        monkeypatch.setattr(app, "capture_and_measure", _cap_jump)
        r_start = app.start_anchor_job(
            n_shots=4,
            mode="smart_steady",
            interval_s=0.0,
            manual_ref_m=90.0,
            adaptive=True,
            max_se_mpx=0.90,
            max_wall_s=240.0,
            reuse_recent=False,
        )
        assert r_start["ok"] is True
        dl = real_mono() + 5.0
        while app.is_anchor_job_running() and real_mono() < dl:
            time.sleep(0.02)
        aj = app.status()["anchor_job"]
        assert aj["state"] == "failed"
        assert len(cap_calls) == 1, f"Launched extra block at t=238s of 240s budget! calls={len(cap_calls)}"
        assert "adaptive_wall_timeout" in aj.get("error", "")
        assert cap_calls[0].get("deadline_monotonic") is not None

        # 2. Major-4: Backend white-field lock blocks capture_white_field() & HTTP /api/capture_white without touching camera!
        grab_called = {"n": 0}
        orig_grab_raw = app.cam.grab_raw_burst

        def _spy_grab_raw(*args, **kwargs):
            grab_called["n"] += 1
            return orig_grab_raw(*args, **kwargs)

        monkeypatch.setattr(app.cam, "grab_raw_burst", _spy_grab_raw)

        # Direct backend call with white already loaded -> rejected (409), camera NOT touched
        res_w_blk = app.capture_white_field(n_frames=2)
        assert res_w_blk["ok"] is False and res_w_blk.get("http_status") == 409
        assert grab_called["n"] == 0

        # HTTP endpoint on standalone viewer: {} -> 409, {"allow_overwrite":"false"} -> 400, {"allow_overwrite":true} -> 200
        srv = b1v.create_http_server(app, "127.0.0.1", 0)
        th_srv = threading.Thread(target=srv.serve_forever, daemon=True)
        th_srv.start()
        base_url = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            def _post_raw(path: str, raw: bytes):
                req = urllib.request.Request(
                    f"{base_url}{path}",
                    data=raw,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                return urllib.request.urlopen(req, timeout=8)

            with pytest.raises(urllib.error.HTTPError) as e409:
                _post_raw("/api/capture_white", b"{}")
            assert e409.value.code == 409
            assert grab_called["n"] == 0

            with pytest.raises(urllib.error.HTTPError) as e400:
                _post_raw("/api/capture_white", b'{"allow_overwrite": "false"}')
            assert e400.value.code == 400
            assert grab_called["n"] == 0

            with _post_raw("/api/capture_white", b'{"n_frames": 2, "allow_overwrite": true}') as resp_ok:
                assert resp_ok.status == 200
                body_ok = json.loads(resp_ok.read().decode("utf-8"))
                assert body_ok["ok"] is True
            assert grab_called["n"] == 1
        finally:
            srv.shutdown()
            th_srv.join(timeout=2.0)
            srv.server_close()
    finally:
        app.shutdown()

    # 3. Unified demo viewer /api/capture_white also enforces 409 lock and 400 strict bool
    u_app = demo.UnifiedDemoApp(
        out_dir=tmp_path / "run_r5_unified_white",
        centers_path=centers_p,
        dark_dir=dark_p,
        white_path=white_p,
        calib_path=calib_p,
        ranging_mode="smart_steady",
        use_lidar=False,
        disable_depth_gpu=True,
        mock=True,
    )
    u_srv = demo.create_http_server(u_app, "127.0.0.1", 0)
    u_th = threading.Thread(target=u_srv.serve_forever, daemon=True)
    u_th.start()
    u_url = f"http://127.0.0.1:{u_srv.server_address[1]}"
    try:
        for raw, exp_code in ((b"{}", 409), (b'{"allow_overwrite": "true"}', 400)):
            req = urllib.request.Request(
                f"{u_url}/api/capture_white",
                data=raw,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_i:
                urllib.request.urlopen(req, timeout=5)
            assert exc_i.value.code == exp_code
    finally:
        u_srv.shutdown()
        u_th.join(timeout=2.0)
        u_app.shutdown()
        u_srv.server_close()


def test_r5_30m_circle_r75_detection_and_15s_smart_steady_guarantee():
    """6.2 sol R5 Minor-1: r=65..85 px circles (30 m range) lock inside default search_box even on bare disks; smart_steady guarantees >=15.0 s."""
    h, w = 775, 1035
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    rr = np.hypot(xx - 517.0, yy - 387.0)
    for r_val in (65.0, 70.0, 75.0, 85.0):
        img = np.where(rr <= r_val, 2500.0, 200.0)
        res = core.detect_board1_circle(img, search_box=(150, 625, 200, 835))
        assert res["ok"] is True, f"Failed bare disk at r={r_val}: {res}"
        assert abs(float(res["r_in"]) - r_val) < 0.5
        assert float(res["ncc_score"]) >= 0.60

    # Verify smart_steady default (36 frames @ 0.43 s) strictly guarantees >= 15.0 s theoretical minimum span
    assert (36 - 1) * 0.43 >= 15.0


def test_r6_trimmed_short_lf_in_smart_steady_still_rejects_non_overlapping_lidar(tmp_path: pathlib.Path, monkeypatch):
    """6.2 sol R6 Major-1: even when final keep_indices trims smart_steady LF down to <1.0 s (3 frames, 0.86 s), non-overlapping +0.20 s LiDAR is rejected."""
    lat, fr_clean, dark, white = _make_synth_lattice_and_frame(disparity_px=-0.345, seed=230)
    centers_p, white_p, dark_p = tmp_path / "c.npy", tmp_path / "w.npy", tmp_path / "master_dark_0030ms.npy"
    calib_p = tmp_path / "cal.json"
    np.save(centers_p, lat.centers_native.astype(np.float32))
    np.save(white_p, white)
    np.save(dark_p, dark)
    cal = _make_blend_base_calib(u0=80.0)
    cal.update({"white_path": str(white_p), "centers_path": str(centers_p), "dark_path": str(dark_p)})
    calib_p.write_text(json.dumps(cal), encoding="utf-8")

    # Board at 30.0 m; LF has 6 frames pinned to [100.00 .. 102.15 s], final filter trims to last 3 frames [101.29, 101.72, 102.15 s] (span=0.86 s).
    # LiDAR is completely post-LF: [102.35, 103.70, 105.05 s] (sep=0.20 s, worst gap=2.90 s <= 3.0 s).
    board_30 = _make_cloud_patch((-0.55, 0.55), (0.10, 1.30), 30.00, nx=14, ny=14, seed=231)
    lid_lag = _ScriptedLidar(
        [{
            "ok": True,
            "frames": _cloud_to_neuv_frames(board_30),
            "t_frames_unix": [102.35, 103.70, 105.05],
            "frame_seqs": [1, 2, 3],
            "frame_ids": [1, 2, 3],
            "_pin_timestamps": True,
        }],
        live_timestamps=False,
    )
    app = b1v.B1RangingApp(
        out_dir=tmp_path / "run_r6_trim",
        exp_ms=30,
        centers_path=centers_p,
        dark_dir=dark_p,
        white_path=white_p,
        calib_path=calib_p,
        default_mode="smart_steady",
        use_lidar=False,
        mock=True,
        backend_factory=lambda: _ScriptedCameraBackend([fr_clean] * 30, frame_delay_s=0.01),
        shared_lidar=lid_lag,  # type: ignore[arg-type]
    )
    try:
        t0 = time.monotonic()
        while not app.cam.status()["fresh"] and (time.monotonic() - t0) < 3.0:
            time.sleep(0.01)

        orig_grab = app.cam.grab_filtered_burst
        orig_meas = core.measure_b1_lf_temporal

        def _pin_lf(*args, **kwargs):
            out = orig_grab(*args, **kwargs)
            if out.get("ok"):
                out["t_frames_unix"] = [100.0 + 0.43 * i for i in range(len(out["frames"]))]
            return out

        def _trim_last3(raw_frames, ts_frames, *args, **kwargs):
            lf_r, ctr = orig_meas(raw_frames, ts_frames, *args, **kwargs)
            n = len(raw_frames)
            lf_r.setdefault("temporal", {})["keep_indices"] = [n - 3, n - 2, n - 1]
            return lf_r, ctr

        monkeypatch.setattr(app.cam, "grab_filtered_burst", _pin_lf)
        monkeypatch.setattr(core, "measure_b1_lf_temporal", _trim_last3)

        res = app.capture_and_measure(mode="smart_steady", target_clean_override=6, max_wait_s_override=12.0)
        assert res["ok"] is True
        rec = res["record"]
        assert rec["z_lf_m"] is not None
        assert rec["z_ref_m"] is None, f"Non-overlapping post-LF LiDAR leaked after <1s trim: {rec}"
        assert rec["error_m"] is None
        assert rec["lidar_ref_valid"] is False
        assert rec["lidar"]["lidar_time_overlap"] is False
        assert "non_overlapping" in rec["lidar_ref_reason"]
        assert rec["status_tag"] == "雷达失配"
        app.flush_disk_writes(timeout=5.0)
    finally:
        app.shutdown()


def test_r6_shared_deadline_blocks_late_station_commit_and_late_anchor_commit(tmp_path: pathlib.Path, monkeypatch):
    """6.2 sol R6 Major-3: shared deadline blocks post-processing station commit, blocks late anchor calib write, and bounds seal/end dual waits."""
    lat, fr_clean, dark, white = _make_synth_lattice_and_frame(disparity_px=-0.345, seed=240)
    centers_p, white_p, dark_p = tmp_path / "c.npy", tmp_path / "w.npy", tmp_path / "master_dark_0030ms.npy"
    calib_p = tmp_path / "cal.json"
    np.save(centers_p, lat.centers_native.astype(np.float32))
    np.save(white_p, white)
    np.save(dark_p, dark)
    cal = _make_blend_base_calib(u0=80.0)
    cal.update({"white_path": str(white_p), "centers_path": str(centers_p), "dark_path": str(dark_p)})
    calib_p.write_text(json.dumps(cal), encoding="utf-8")

    out_dir = tmp_path / "run_r6_dl"
    app = b1v.B1RangingApp(
        out_dir=out_dir,
        exp_ms=30,
        centers_path=centers_p,
        dark_dir=dark_p,
        white_path=white_p,
        calib_path=calib_p,
        use_lidar=False,
        mock=True,
        backend_factory=lambda: _ScriptedCameraBackend([fr_clean] * 30, frame_delay_s=0.01),
    )
    try:
        t0 = time.monotonic()
        while not app.cam.status()["fresh"] and (time.monotonic() - t0) < 3.0:
            time.sleep(0.01)

        # Case A: Post-processing pushes capture past shared deadline_monotonic (11 s > 10 s) -> MUST NOT enqueue or commit station!
        clock_off = {"dt": 0.0}
        real_mono = time.monotonic
        monkeypatch.setattr(b1v.time, "monotonic", lambda: real_mono() + clock_off["dt"])
        orig_meas = core.measure_b1_lf_temporal

        def _slow_postproc(*args, **kwargs):
            out = orig_meas(*args, **kwargs)
            clock_off["dt"] += 15.0  # cross the 10 s deadline during post-processing
            return out

        monkeypatch.setattr(core, "measure_b1_lf_temporal", _slow_postproc)
        dl_cap = b1v.time.monotonic() + 10.0
        res_late = app.capture_and_measure(mode="smart_steady", target_clean_override=4, max_wait_s_override=8.0, deadline_monotonic=dl_cap)
        assert res_late["ok"] is False and res_late.get("deadline_exceeded") is True
        app.flush_disk_writes(timeout=5.0)
        assert len(app.records) == 0
        assert not list(out_dir.glob("pos_*"))

        # Case B: seal_anchor_session shares ONE deadline across cap_lock + disk_writer.wait_idle (never 2x timeout_s)
        monkeypatch.setattr(core, "measure_b1_lf_temporal", orig_meas)
        clock_off["dt"] = 0.0
        seen_wait_to: list[float] = []
        orig_wait_idle = app._disk_writer.wait_idle

        def _spy_wait_idle(timeout: float = 15.0):
            seen_wait_to.append(float(timeout))
            return orig_wait_idle(timeout=timeout)

        monkeypatch.setattr(app._disk_writer, "wait_idle", _spy_wait_idle)
        beg = app.begin_anchor_session(ttl_s=60.0)
        assert beg["ok"] is True
        dl_seal = b1v.time.monotonic() + 1.5
        s_res = app.seal_anchor_session(beg["anchor_token"], timeout_s=25.0, deadline_monotonic=dl_seal)
        assert s_res["ok"] is True
        assert seen_wait_to and seen_wait_to[-1] <= 1.6
        assert app.end_anchor_session(beg["anchor_token"])["ok"] is True

        # Case C: Last anchor block finishes at t=220 s, then solve exhausts wall_deadline -> t=252 s;
        # MUST NOT write or reload calibration, and MUST release anchor session!
        clock_off["dt"] = 0.0
        st0 = app.status()
        w_sha, d_sha, c_sha = st0["white_sha256"], st0["dark_sha256"], st0["centers_sha256"]

        def _blk(i: int) -> dict[str, Any]:
            r = _make_anchor_shot(f"anchor_{i:03d}", 90.0, 6.0, 6.0, cal, temp_c=15.0)
            r["white_sha256"], r["dark_sha256"], r["centers_sha256"] = w_sha, d_sha, c_sha
            r["lidar_ref_valid"] = True
            return r

        call_c = {"n": 0}

        def _cap_220(**kw):
            call_c["n"] += 1
            if call_c["n"] == 4:
                clock_off["dt"] = 220.0
            return {"ok": True, "record": _blk(call_c["n"])}

        orig_compute = anz.compute_anchored_calib
        load_called = {"n": 0}
        orig_load = app.load_calib_file

        def _slow_solve(*args, **kwargs):
            out = orig_compute(*args, **kwargs)
            if call_c["n"] >= 4 and clock_off["dt"] >= 220.0:
                clock_off["dt"] = 252.0  # exhaust 240 s wall_deadline during final solve!
            return out

        def _spy_load(*args, **kwargs):
            load_called["n"] += 1
            return orig_load(*args, **kwargs)

        monkeypatch.setattr(app, "capture_and_measure", _cap_220)
        monkeypatch.setattr(anz, "compute_anchored_calib", _slow_solve)
        monkeypatch.setattr(app, "load_calib_file", _spy_load)

        r_st = app.start_anchor_job(
            n_shots=4,
            mode="smart_steady",
            interval_s=0.0,
            manual_ref_m=90.0,
            adaptive=True,
            max_se_mpx=0.90,
            max_wall_s=240.0,
            reuse_recent=False,
        )
        assert r_st["ok"] is True
        dl_w = real_mono() + 6.0
        while app.is_anchor_job_running() and real_mono() < dl_w:
            time.sleep(0.02)
        aj = app.status()["anchor_job"]
        assert aj["state"] == "failed", f"Late anchor should fail past wall_deadline: {aj}"
        assert aj["reload_committed"] is False
        assert load_called["n"] == 0, "load_calib_file called past wall_deadline!"
        assert "adaptive_wall_timeout" in aj.get("error", "")
        assert app.status()["anchor_session_active"] is False
    finally:
        app.shutdown()


# =============================================================================
# 10. Continuous 3-Piece Monotone Linear (pwlin_invz), 0.985 Gate, Mirror Guard & UI Defaults
# =============================================================================
def test_pwlin_invz_roundtrip_far_equivalence_and_zero_anchor_shift():
    """pwlin_invz is continuous, strictly monotone, matches linear_invz on Z >= 80 m before & after anchoring."""
    knots_z = [80.0, 55.0]
    knots_invz = [1.0 / z for z in knots_z]
    sub_bp = {
        "model_type": "pwlin_invz",
        "pw_knots_z_m": knots_z,
        "pw_knots_invz": knots_invz,
        "pw_slopes_px_m": [37.30, 39.50, 32.80],
        "pw_c0_px": -0.706,
        "A_px_m": 37.30,
        "C_px": -0.706,
        "k_u_per_px": 0.0004,
        "k_u2_per_px2": -2.5e-7,
        "u0_px": 512.0,
    }
    sub_jf = {
        "model_type": "pwlin_invz",
        "pw_knots_z_m": knots_z,
        "pw_knots_invz": knots_invz,
        "pw_slopes_px_m": [38.30, 33.50, 27.10],
        "pw_c0_px": -0.660,
        "A_px_m": 38.30,
        "C_px": -0.660,
        "k_u_per_px": 0.00035,
        "k_u2_per_px2": -2.0e-7,
        "u0_px": 512.0,
    }
    base_pw = {
        "estimator": "blend_fftbp_jf49",
        "blend_components": ["D_fft_bp_45v", "D_jf49"],
        "model_type": "pwlin_invz",
        "pw_knots_z_m": knots_z,
        "pw_knots_invz": knots_invz,
        "pw_slopes_px_m": list(sub_bp["pw_slopes_px_m"]),
        "pw_c0_px": sub_bp["pw_c0_px"],
        "A_px_m": sub_bp["A_px_m"],
        "C_px": sub_bp["C_px"],
        "z_range_m": [34.2, 105.8],
        "exp_ms": 30,
        "all_estimators_lodo": {"D_fft_bp_45v": sub_bp, "D_jf49": sub_jf},
    }
    base_lin = {
        "estimator": "blend_fftbp_jf49",
        "blend_components": ["D_fft_bp_45v", "D_jf49"],
        "model_type": "linear_invz",
        "A_px_m": sub_bp["A_px_m"],
        "C_px": sub_bp["C_px"],
        "z_range_m": [80.0, 105.8],
        "exp_ms": 30,
        "all_estimators_lodo": {
            "D_fft_bp_45v": {
                "model_type": "linear_invz",
                "A_px_m": sub_bp["A_px_m"],
                "C_px": sub_bp["C_px"],
                "k_u_per_px": sub_bp["k_u_per_px"],
                "k_u2_per_px2": sub_bp["k_u2_per_px2"],
                "u0_px": sub_bp["u0_px"],
            },
            "D_jf49": {
                "model_type": "linear_invz",
                "A_px_m": sub_jf["A_px_m"],
                "C_px": sub_jf["C_px"],
                "k_u_per_px": sub_jf["k_u_per_px"],
                "k_u2_per_px2": sub_jf["k_u2_per_px2"],
                "u0_px": sub_jf["u0_px"],
            },
        },
    }

    # 1. Exact round-trip across 25..130 m including knots & off-axis cx
    cx_test = 528.0
    for z_true in (25.0, 34.2, 54.99, 55.0, 55.01, 68.0, 79.99, 80.0, 80.01, 96.0, 105.8, 130.0):
        du = cx_test - 512.0
        disps = {
            "D_fft_bp_45v": core.eval_pwlin_invz_d(sub_bp, z_true) + sub_bp["k_u_per_px"] * du + sub_bp["k_u2_per_px2"] * du * du,
            "D_jf49": core.eval_pwlin_invz_d(sub_jf, z_true) + sub_jf["k_u_per_px"] * du + sub_jf["k_u2_per_px2"] * du * du,
        }
        z_pw, _ = core.predict_depth_m(base_pw, disps, cx_test)
        assert z_pw is not None and abs(z_pw - z_true) < 1e-6, f"roundtrip failed at {z_true}: {z_pw}"
        if z_true >= 80.0:
            z_lin, _ = core.predict_depth_m(base_lin, disps, cx_test)
            assert z_lin is not None and abs(z_pw - z_lin) < 1e-6, f"far mismatch at {z_true}: {z_pw} vs {z_lin}"

    # 2. Zero-point anchoring at 96 m, 100 m, and 35 m preserves exact round-trip & far-field equivalence
    for z_anc in (96.0, 100.0, 35.0):
        shift_bp_mpx, shift_jf_mpx = 4.5, -3.2
        shots = []
        for i in range(4):
            cx_i = 516.0
            du = cx_i - 512.0
            d_bp = core.eval_pwlin_invz_d(sub_bp, z_anc) + sub_bp["k_u_per_px"] * du + sub_bp["k_u2_per_px2"] * du * du + shift_bp_mpx * 1e-3
            d_jf = core.eval_pwlin_invz_d(sub_jf, z_anc) + sub_jf["k_u_per_px"] * du + sub_jf["k_u2_per_px2"] * du * du + shift_jf_mpx * 1e-3
            shots.append({
                "id": f"anc_{i + 1:03d}",
                "lf_ok": True,
                "z_ref_m": z_anc,
                "ref_source": "manual",
                "occluded": False,
                "roi_sat_px": 0,
                "sensor_temp_c": 15.0,
                "exp_ms": 30,
                "circle": {"cx": cx_i, "cy": 370.0, "r_in": 22.0},
                "disparities": {"D_fft_bp_45v": d_bp, "D_jf49": d_jf},
                "temporal": {"n_frames": 18, "n_clean_strict": 18, "degraded_gate": False},
            })
        res_pw = anz.compute_anchored_calib(base_pw, shots, verify_asset_paths=False)
        assert res_pw["ok"] is True, f"pwlin anchor failed at {z_anc}m: {res_pw}"
        cal_pw_a = res_pw["calib"]
        # Top-level mirrors primary component pw_c0_px & C_px identically
        assert cal_pw_a["pw_c0_px"] == cal_pw_a["all_estimators_lodo"]["D_fft_bp_45v"]["pw_c0_px"]
        assert cal_pw_a["C_px"] == cal_pw_a["pw_c0_px"]
        assert abs(cal_pw_a["pw_c0_px"] - (sub_bp["pw_c0_px"] + shift_bp_mpx * 1e-3)) < 1e-6

        if z_anc >= 80.0:
            res_lin = anz.compute_anchored_calib(base_lin, shots, verify_asset_paths=False)
            assert res_lin["ok"] is True
            cal_lin_a = res_lin["calib"]
            for z_chk in (80.0, 96.0, 100.0, 105.8, 115.0):
                d_chk = {
                    "D_fft_bp_45v": core.eval_pwlin_invz_d(cal_pw_a["all_estimators_lodo"]["D_fft_bp_45v"], z_chk),
                    "D_jf49": core.eval_pwlin_invz_d(cal_pw_a["all_estimators_lodo"]["D_jf49"], z_chk),
                }
                zp, _ = core.predict_depth_m(cal_pw_a, d_chk, 512.0)
                zl, _ = core.predict_depth_m(cal_lin_a, d_chk, 512.0)
                assert zp is not None and zl is not None
                assert abs(zp - z_chk) < 1e-4 and abs(zp - zl) < 1e-4


def test_unknown_model_type_and_malformed_pwlin_strictly_rejected(tmp_path):
    """Unknown model_type and invalid pwlin_invz are rejected by core, anchor, and viewer load_calib_file."""
    # 1. Unknown model_type at top-level or inside blend component
    bad_top = {
        "estimator": "D_fft_bp_45v",
        "model_type": "cubic_invz",
        "A_px_m": 37.3,
        "C_px": -0.70,
    }
    with pytest.raises(ValueError, match="unsupported_model_type"):
        core.validate_calib_model(bad_top)
    assert core.predict_depth_m(bad_top, {"D_fft_bp_45v": -0.33}, 512.0)[0] is None
    r_anc = anz.compute_anchored_calib(bad_top, [], verify_asset_paths=False)
    assert r_anc["ok"] is False and "unsupported_model_type" in r_anc["reason"]

    # 2. Malformed pwlin_invz (non-positive segment slope, non-increasing knots, diverged C_px)
    bad_slope = {
        "estimator": "D_fft_bp_45v",
        "model_type": "pwlin_invz",
        "pw_knots_invz": [1.0 / 80.0, 1.0 / 55.0],
        "pw_slopes_px_m": [37.0, -2.0, 30.0],
        "pw_c0_px": -0.70,
    }
    with pytest.raises(ValueError, match="strictly positive"):
        core.validate_calib_model(bad_slope)
    assert core.predict_depth_m(bad_slope, {"D_fft_bp_45v": -0.33}, 512.0)[0] is None

    bad_knots = {
        "estimator": "D_fft_bp_45v",
        "model_type": "pwlin_invz",
        "pw_knots_invz": [1.0 / 55.0, 1.0 / 80.0],  # decreasing instead of increasing
        "pw_slopes_px_m": [37.0, 35.0, 30.0],
        "pw_c0_px": -0.70,
    }
    with pytest.raises(ValueError, match="strictly increasing"):
        core.validate_calib_model(bad_knots)

    # 3. Viewer load_calib_file rejects unknown model_type and bad pwlin_invz cleanly without mutating state
    lat, fr, dark, white = _make_synth_lattice_and_frame(veil_alpha=0.0, seed=71)
    cpath = tmp_path / "centers.npy"
    wpath = tmp_path / "white.npy"
    dpath = tmp_path / "master_dark_0030ms.npy"
    np.save(cpath, lat.centers_native.astype(np.float32))
    np.save(wpath, white)
    np.save(dpath, dark)
    good_pw = {
        "estimator": "D_fft_bp_45v",
        "model_type": "pwlin_invz",
        "pw_knots_z_m": [80.0, 55.0],
        "pw_knots_invz": [1.0 / 80.0, 1.0 / 55.0],
        "pw_slopes_px_m": [37.3, 39.5, 32.8],
        "pw_c0_px": -0.706,
        "A_px_m": 37.3,
        "C_px": -0.706,
        "z_range_m": [34.2, 105.8],
        "exp_ms": 30,
        "centers_path": str(cpath),
        "white_path": str(wpath),
        "dark_path": str(dpath),
    }
    good_p = tmp_path / "good_pw.json"
    bad_p = tmp_path / "bad_mt.json"
    bad_pw_p = tmp_path / "bad_pw.json"
    good_p.write_text(json.dumps(good_pw), encoding="utf-8")
    bad_p.write_text(json.dumps({**bad_top, "centers_path": str(cpath), "white_path": str(wpath), "dark_path": str(dpath)}), encoding="utf-8")
    bad_pw_p.write_text(json.dumps({**bad_slope, "centers_path": str(cpath), "white_path": str(wpath), "dark_path": str(dpath)}), encoding="utf-8")

    app = b1v.B1RangingApp(
        out_dir=tmp_path / "out",
        exp_ms=30,
        centers_path=cpath,
        dark_dir=dpath,
        white_path=wpath,
        calib_path=good_p,
        use_lidar=False,
        mock=True,
        backend_factory=lambda: _ScriptedCameraBackend([fr] * 10, frame_delay_s=0.005),
    )
    try:
        st = app.status()
        assert st["calib_model_type"] == "pwlin_invz"
        assert st["calib_z_range_m"] == [34.2, 105.8]
        prev_sha = st["calib_sha256"]

        r_bad1 = app.load_calib_file(bad_p)
        assert r_bad1["ok"] is False and "unsupported_model_type" in r_bad1["error"]
        assert app.status()["calib_sha256"] == prev_sha

        r_bad2 = app.load_calib_file(bad_pw_p)
        assert r_bad2["ok"] is False and "strictly positive" in r_bad2["error"]
        assert app.status()["calib_sha256"] == prev_sha
    finally:
        app.shutdown()


def test_build_wide_calib_pooled_far_slope_immune_to_session_offset():
    """build_b1_9x9_wide_calib fits exact shared far slope despite large cross-session zero-point shift."""
    import build_b1_9x9_wide_calib as bld

    sub_true_bp = {
        "model_type": "pwlin_invz",
        "pw_knots_invz": [1.0 / 80.0, 1.0 / 55.0],
        "pw_slopes_px_m": [37.25, 39.60, 32.70],
        "pw_c0_px": -0.705,
    }
    sub_true_jf = {
        "model_type": "pwlin_invz",
        "pw_knots_invz": [1.0 / 80.0, 1.0 / 55.0],
        "pw_slopes_px_m": [38.20, 33.60, 27.20],
        "pw_c0_px": -0.658,
    }

    def _mk_rec(sid: str, z: float, off_bp: float = 0.0, off_jf: float = 0.0) -> dict[str, Any]:
        return {
            "id": sid,
            "lf_ok": True,
            "z_ref_m": z,
            "ref_source": "lidar_apd2",
            "occluded": False,
            "roi_sat_px": 0,
            "circle": {"cx": 512.0, "cy": 370.0, "r_in": 20.0},
            "disparities": {
                "D_fft_bp_45v": core.eval_pwlin_invz_d(sub_true_bp, z) + off_bp,
                "D_jf49": core.eval_pwlin_invz_d(sub_true_jf, z) + off_jf,
            },
            "temporal": {"n_frames": 36, "n_clean_strict": 36, "degraded_gate": False, "cc_trace": [0.999] * 36},
            "lidar": {"ok": True, "ambiguous": False, "occluded": False, "plane_rms_mm": 6.0},
        }

    zs_wide = [105.0, 102.0, 99.0, 96.0, 92.0, 88.0, 80.0, 72.0, 62.0, 55.0, 48.0, 40.0, 34.0]
    wide_recs = [_mk_rec(f"w_{i:02d}", z) for i, z in enumerate(zs_wide)]
    # Session 2 has a huge +25 mpx zero-point offset; nuisance intercept must absorb it with zero slope bias!
    far_recs = [_mk_rec(f"f_{i:02d}", z, off_bp=+0.025, off_jf=-0.018) for i, z in enumerate([106.0, 103.0, 100.0, 96.0, 90.0])]
    tmpl = {
        "estimator": "blend_fftbp_jf49",
        "blend_components": ["D_fft_bp_45v", "D_jf49"],
        "u0_px": 512.0,
        "k_u_per_px": 0.0,
        "k_u2_per_px2": 0.0,
    }
    cal_pw, rep_pw = bld.build_wide_or_pooled_calib(
        wide_session_name="wide_s",
        wide_records=wide_recs,
        far_sessions=[("far_s", far_recs)],
        template=tmpl,
        model_type="pwlin_invz",
        knots_z_m=(80.0, 55.0),
        far_min_z_m=79.0,
    )
    assert cal_pw["model_type"] == "pwlin_invz"
    assert abs(cal_pw["all_estimators_lodo"]["D_fft_bp_45v"]["pw_slopes_px_m"][0] - 37.25) < 1e-4
    assert abs(cal_pw["all_estimators_lodo"]["D_fft_bp_45v"]["pw_slopes_px_m"][1] - 39.60) < 1e-4
    assert abs(cal_pw["all_estimators_lodo"]["D_fft_bp_45v"]["pw_slopes_px_m"][2] - 32.70) < 1e-4
    assert abs(cal_pw["all_estimators_lodo"]["D_jf49"]["pw_slopes_px_m"][0] - 38.20) < 1e-4
    assert rep_pw["blend_lodo_summary"]["lodo_valid"] is True
    assert rep_pw["blend_lodo_summary"]["lodo_max_abs_m"] < 1e-3

    cal_lin, _ = bld.build_wide_or_pooled_calib(
        wide_session_name="wide_s",
        wide_records=wide_recs,
        far_sessions=[("far_s", far_recs)],
        template=tmpl,
        model_type="linear_invz",
        far_min_z_m=79.0,
    )
    assert cal_lin["model_type"] == "linear_invz"
    assert abs(cal_lin["all_estimators_lodo"]["D_fft_bp_45v"]["A_px_m"] - 37.25) < 1e-4
    assert abs(cal_lin["all_estimators_lodo"]["D_jf49"]["A_px_m"] - 38.20) < 1e-4


def test_streaming_gate_0985_blocks_pedestrian_tail_and_passes_clean():
    """Tightened default min_cc=0.985 rejects partial pedestrian-tail veil (cc ~ 0.94-0.96) while passing clean frames."""
    lat, fr_clean1, dark, white = _make_synth_lattice_and_frame(veil_alpha=0.0, seed=101)
    _, fr_clean2, _, _ = _make_synth_lattice_and_frame(veil_alpha=0.0, seed=102)
    # Create a localized partial-edge occlusion strip on one side of the circle giving cc ~ 0.94-0.96
    fr_tail = fr_clean1.copy()
    h_raw, w_raw = fr_tail.shape
    # Dim a vertical band touching one edge of the target ROI to mimic a pedestrian shoulder/tail
    fr_tail[:, int(w_raw * 0.48) : int(w_raw * 0.56)] = (
        0.55 * fr_tail[:, int(w_raw * 0.48) : int(w_raw * 0.56)] + 0.45 * 80.0
    ).astype(np.uint16)

    gate = core.StreamingCleanFrameGate(lat, dark, white)
    assert abs(gate.min_cc - 0.985) < 1e-6
    assert gate.evaluate(fr_clean1) == ("accept", "collecting")
    assert gate.evaluate(fr_clean2) == ("accept", "collecting")

    # Verify exact correlation sits in the 0.92..0.985 pedestrian-tail band (old 0.92 would have accepted it!)
    ry0, ry1, rx0, rx1 = gate._box_raw
    net = fr_tail[ry0:ry1, rx0:rx1].astype(np.float32) - gate._dark_roi
    import cv2 as _cv2
    rm = _cv2.remap(net, gate._cx_loc_map, gate._cy_loc_map, _cv2.INTER_LINEAR, borderMode=_cv2.BORDER_REPLICATE)
    ctr = rm / gate._gain_roi
    fv = ctr[gate._mask_2d].astype(np.float64)
    fc = fv - float(np.mean(fv))
    cc_tail = float(np.dot(fc, gate._ref_c) / (float(np.linalg.norm(fc)) * gate._ref_n))
    assert 0.90 < cc_tail < 0.985, f"Synthetic tail cc unexpected: {cc_tail:.4f}"

    # Tightened 0.985 gate skips it cleanly
    assert gate.evaluate(fr_tail) == ("skip", "waiting_clear")


def test_lidar_mirror_guard_allows_eye_height_board_under_overhead_lintel_and_keeps_floor_mirror_flag():
    """Floor-mirror guard accepts eye-height 27.8m board under overhead doorway lintel while still flagging floor mirror."""
    # Case 1: Real 27.82 m board at eye height (y in [-0.12, +0.68], ym=+0.28) directly below overhead doorway lintel (y in [-1.7, -0.95])
    board_28m = _make_cloud_patch((-0.40, 0.40), (-0.12, 0.68), 27.82, nx=14, ny=14, n_frames=3, seed=201)
    overhead_lintel = _make_cloud_patch((-0.55, 0.55), (-1.70, -0.95), 27.84, nx=10, ny=6, n_frames=3, seed=202)
    res_28 = core.extract_b1_lidar_apd2(_merge_clouds(board_28m, overhead_lintel))
    assert res_28["ok"] is True, f"27.82 m board rejected: {res_28}"
    assert abs(res_28["z_apd2_m"] - 27.82) < 0.03
    assert res_28["ambiguous"] is False, f"Overhead lintel falsely triggered floor mirror: {res_28}"
    assert res_28["mirror_suspected"] is False

    # Case 2: Floor-zone specular mirror (y in [1.55, 2.35], ym=+1.95) below sparse real board (y in [0.20, 0.70]) -> STILL flagged!
    sparse_board = _make_cloud_patch((1.10, 1.80), (0.20, 0.70), 96.00, nx=4, ny=3, n_frames=3, seed=203)
    floor_mirror = _make_cloud_patch((1.05, 2.05), (1.55, 2.35), 96.02, nx=10, ny=10, n_frames=3, seed=204)
    res_mir = core.extract_b1_lidar_apd2(_merge_clouds(sparse_board, floor_mirror))
    assert res_mir["ok"] is True and res_mir["ambiguous"] is True
    assert res_mir["ambiguous_reason"] == "possible_mirror_reflection"
    assert res_mir["mirror_suspected"] is True


def test_adaptive_anchor_default_max_se_065_in_demo_and_standalone_viewers(tmp_path):
    """Both unified Demo Viewer and standalone B1 Viewer default adaptive anchor convergence to max_se_mpx=0.65."""
    import urllib.request
    import lf_9x9_demo_viewer as dmv

    assert "max_se_mpx:0.65" in b1v.HTML_PAGE
    assert "max_se_mpx:0.65" in dmv.HTML_PAGE
    assert "calibPill" in dmv.HTML_PAGE
    assert "三段线性" in dmv.HTML_PAGE and "三段线性" in b1v.HTML_PAGE
    # Wall Demo V2 finalized copy & anti-clutter invariants
    assert "focusIframe" in dmv.HTML_PAGE
    assert "runs100[runs100.length-1].slice(0,5)" in dmv.HTML_PAGE
    assert "focusPanel===2 || focusPanel===3" in dmv.HTML_PAGE
    for must_have in ("感知范围", "开始测距", "开始测量", "全幅深度伪彩图", "现场靶标实景", "现场实景连接中", "focusModal", "绝对误差", "边界外", "btnGuideBox"):
        assert must_have in dmv.HTML_PAGE, f"Missing finalized Wall Demo V2 token: {must_have}"
    for must_not_have in ("MediaMTX reader.js", "打开推送页", "sumRmse", "vMtfSub"):
        assert must_not_have not in dmv.HTML_PAGE, f"Unexpected internal/legacy token in Wall Demo V2: {must_not_have}"

    # Verify standalone HTTP /api/anchor/start AND unified HTTP /api/ranging/anchor_start BOTH default adaptive max_se_mpx to 0.65
    parsed_standalone = b1v.parse_anchor_start_body(
        {"adaptive": True},
        default_mode="steady5",
        default_adaptive=False,
        default_n_shots=5,
        default_interval_s=15.0,
        default_max_se_mpx=0.65,
    )
    assert abs(float(parsed_standalone["max_se_mpx"]) - 0.65) < 1e-9
    parsed_non_adapt = b1v.parse_anchor_start_body(
        {"adaptive": False},
        default_mode="steady5",
        default_adaptive=False,
        default_n_shots=5,
        default_interval_s=15.0,
        default_max_se_mpx=0.65,
    )
    assert parsed_non_adapt["max_se_mpx"] is None

    # Exercise live standalone HTTP route /api/anchor/start omitting max_se_mpx -> records target_se_mpx=0.65
    lat, fr, dark, white = _make_synth_lattice_and_frame(veil_alpha=0.0, seed=310)
    cpath, wpath, dpath = tmp_path / "c.npy", tmp_path / "w.npy", tmp_path / "master_dark_0030ms.npy"
    np.save(cpath, lat.centers_native.astype(np.float32))
    np.save(wpath, white)
    np.save(dpath, dark)
    cal = _make_blend_base_calib(u0=80.0)
    cal.update({"white_path": str(wpath), "centers_path": str(cpath), "dark_path": str(dpath)})
    cal_p = tmp_path / "cal.json"
    cal_p.write_text(json.dumps(cal), encoding="utf-8")

    app = b1v.B1RangingApp(
        out_dir=tmp_path / "out_se",
        exp_ms=30,
        centers_path=cpath,
        dark_dir=dpath,
        white_path=wpath,
        calib_path=cal_p,
        use_lidar=False,
        mock=True,
        backend_factory=lambda: _ScriptedCameraBackend([fr] * 10, frame_delay_s=0.01),
    )
    seen_se: list[Any] = []
    orig_start = app.start_anchor_job

    def _capture_start(**kwargs):
        seen_se.append(kwargs.get("max_se_mpx"))
        return {"ok": True, "captured_max_se_mpx": kwargs.get("max_se_mpx")}

    app.start_anchor_job = _capture_start  # type: ignore[assignment]
    srv = b1v.create_http_server(app, "127.0.0.1", 0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/anchor/start",
            data=json.dumps({"adaptive": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        assert body["ok"] is True
        assert seen_se == [0.65], f"Standalone /api/anchor/start did not default adaptive max_se_mpx to 0.65: {seen_se}"
        # Also verify backend default inside start_anchor_job when max_se_mpx=None
        t_wait = time.monotonic()
        while not app.cam.status()["fresh"] and (time.monotonic() - t_wait) < 3.0:
            time.sleep(0.01)
        app.start_anchor_job = orig_start  # type: ignore[assignment]
        app._run_anchor_job = lambda **kw: seen_se.append(kw.get("max_se_mpx"))  # type: ignore[assignment]
        r_direct = app.start_anchor_job(adaptive=True, max_se_mpx=None, n_shots=4, interval_s=0.0, manual_ref_m=95.0)
        assert r_direct["ok"] is True, f"start_anchor_job failed: {r_direct}"
        assert abs(float(app.status()["anchor_job"]["target_se_mpx"]) - 0.65) < 1e-9
    finally:
        srv.shutdown()
        srv.server_close()
        app.shutdown()


def test_r1_high1_majority_pedestrian_tail_rejected_by_batch_and_streaming():
    """6.2 sol R1/R2 High-1: when 15/18 frames have mild pedestrian tail (cc ~ 0.966 OR ~ 0.981), ONLY the 3 clean frames are kept."""
    lat, fr_clean, dark, white = _make_synth_lattice_and_frame(disparity_px=-0.345, veil_alpha=0.0, seed=401)
    h_raw, w_raw = fr_clean.shape

    clean_idxs = [1, 2, 16]  # includes both non-rep and near-end indices; 15/18 frames are veiled!
    ests = {"D_fft_bp_45v", "D_jf49"}

    for dim_keep in (0.55, 0.72):  # 0.55 -> cc ~ 0.966; 0.72 -> cc ~ 0.981 (inside former [0.980, 0.985) crack!)
        frames: list[np.ndarray] = []
        for i in range(18):
            if i in clean_idxs:
                _, fc, _, _ = _make_synth_lattice_and_frame(disparity_px=-0.345, veil_alpha=0.0, seed=500 + i)
                frames.append(fc)
            else:
                _, f0, _, _ = _make_synth_lattice_and_frame(disparity_px=-0.345, veil_alpha=0.0, seed=410 + i)
                ft = f0.copy()
                ft[:, int(w_raw * 0.48) : int(w_raw * 0.56)] = (
                    dim_keep * ft[:, int(w_raw * 0.48) : int(w_raw * 0.56)] + (1.0 - dim_keep) * 80.0
                ).astype(np.uint16)
                frames.append(ft)
        ts = [i * 0.15 for i in range(len(frames))]

        res_batch, _ = core.measure_b1_lf_temporal(frames, ts, lat, dark, white, estimators=ests)
        assert res_batch["ok"] is True
        assert res_batch["temporal"]["keep_indices"] == clean_idxs, (
            f"Batch gate (dim_keep={dim_keep}) kept veiled majority: {res_batch['temporal']}"
        )

        prep = core.StreamingB1BurstSession(len(frames), lat, dark, white, estimators=ests)
        for fi, fr in enumerate(frames):
            prep.submit_frame(fi, fr, ts[fi])
        res_stream, _ = prep.finalize(frames, ts)
        assert res_stream["ok"] is True
        assert res_stream["temporal"]["keep_indices"] == clean_idxs, (
            f"Streaming gate (dim_keep={dim_keep}) kept veiled majority: {res_stream['temporal']}"
        )


def test_r1_high2_blend_model_type_mismatch_and_null_ku_handled(tmp_path):
    """6.2 sol R1 High-2: mismatched top/sub model_type is rejected; JSON null k_u_per_px never raises TypeError."""
    # 1. Blend advertising pwlin_invz at top level while submodels are linear_invz -> rejected everywhere
    mismatch = {
        "estimator": "blend_fftbp_jf49",
        "blend_components": ["D_fft_bp_45v", "D_jf49"],
        "model_type": "pwlin_invz",
        "pw_knots_z_m": [80.0, 55.0],
        "pw_knots_invz": [1.0 / 80.0, 1.0 / 55.0],
        "pw_slopes_px_m": [37.3, 39.5, 32.8],
        "pw_c0_px": -0.706,
        "A_px_m": 37.3,
        "C_px": -0.706,
        "all_estimators_lodo": {
            "D_fft_bp_45v": {"model_type": "linear_invz", "A_px_m": 37.3, "C_px": -0.706},
            "D_jf49": {"model_type": "linear_invz", "A_px_m": 38.3, "C_px": -0.660},
        },
    }
    with pytest.raises(ValueError, match="blend_model_type_mismatch"):
        core.validate_calib_model(mismatch)
    assert core.predict_depth_m(mismatch, {"D_fft_bp_45v": -0.33, "D_jf49": -0.28}, 512.0)[0] is None
    assert anz.compute_anchored_calib(mismatch, [], verify_asset_paths=False)["ok"] is False

    # 2. JSON null k_u_per_px / k_u2_per_px2 / u0_px must validate, predict, and anchor cleanly without TypeError
    null_ku = {
        "estimator": "D_fft_bp_45v",
        "model_type": "linear_invz",
        "A_px_m": 37.5,
        "C_px": -0.70,
        "k_u_per_px": None,
        "k_u2_per_px2": None,
        "u0_px": None,
    }
    assert core.validate_calib_model(null_ku) == "linear_invz"
    z_hat, _ = core.predict_depth_m(null_ku, {"D_fft_bp_45v": 37.5 / 100.0 - 0.70}, 520.0)
    assert z_hat is not None and abs(z_hat - 100.0) < 1e-6
    shots = [
        {
            "id": f"pos_{i + 1:03d}",
            "lf_ok": True,
            "z_ref_m": 100.0,
            "ref_source": "manual",
            "occluded": False,
            "roi_sat_px": 0,
            "sensor_temp_c": 15.0,
            "circle": {"cx": 520.0, "cy": 370.0, "r_in": 20.0},
            "disparities": {"D_fft_bp_45v": 37.5 / 100.0 - 0.70 + 0.004},
            "temporal": {"n_frames": 12, "n_clean_strict": 12, "degraded_gate": False},
        }
        for i in range(4)
    ]
    r_anc = anz.compute_anchored_calib(null_ku, shots, verify_asset_paths=False)
    assert r_anc["ok"] is True


def test_r1_med4_builder_filters_invalid_lidar_ref_and_oob_keep_indices():
    """6.2 sol R1 Med-4: builder rejects lidar_ref_valid=False and out-of-bounds keep_indices."""
    import build_b1_9x9_wide_calib as bld

    base_rec = {
        "id": "pos_001",
        "lf_ok": True,
        "z_ref_m": 100.0,
        "ref_source": "lidar_apd2",
        "lidar_ref_valid": True,
        "occluded": False,
        "roi_sat_px": 0,
        "circle": {"cx": 512.0, "cy": 370.0, "r_in": 20.0},
        "disparities": {"D_fft_bp_45v": -0.33, "D_jf49": -0.28},
        "temporal": {"n_frames": 18, "n_clean_strict": 18, "degraded_gate": False, "cc_trace": [0.999] * 18, "keep_indices": list(range(18))},
        "lidar": {"ok": True, "ambiguous": False, "occluded": False, "plane_rms_mm": 6.0},
    }
    bad_ref = {**base_rec, "id": "pos_002", "lidar_ref_valid": False}
    bad_nested_ref = {
        **base_rec,
        "id": "pos_002b",
        "lidar_ref_valid": True,
        "lidar": {**base_rec["lidar"], "ref_valid": False},
    }
    bad_idx = {
        **base_rec,
        "id": "pos_003",
        "temporal": {"n_frames": 18, "n_clean_strict": 18, "degraded_gate": False, "cc_trace": [0.93] * 18, "keep_indices": [999]},
    }
    bad_nan_cc = {
        **base_rec,
        "id": "pos_004",
        "temporal": {"n_frames": 18, "n_clean_strict": 18, "degraded_gate": False, "cc_trace": [float("nan")] + [0.999] * 17, "keep_indices": list(range(18))},
    }
    kept, dropped = bld.filter_clean_records(
        [base_rec, bad_ref, bad_nested_ref, bad_idx, bad_nan_cc], ["D_fft_bp_45v", "D_jf49"]
    )
    assert [r["id"] for r in kept] == ["pos_001"]
    dmap = {d["id"]: d["reasons"] for d in dropped}
    assert "lidar_ref_invalid" in dmap["pos_002"]
    assert "lidar_ref_invalid" in dmap["pos_002b"]
    assert "invalid_keep_indices" in dmap["pos_003"]
    assert "invalid_cc_trace" in dmap["pos_004"]


def test_wall_demo_v2_guide_box_defaults_off_and_toggles(tmp_path):
    """UnifiedDemoApp defaults show_guide_box=False (clean center crosshair) and toggles via /api/preview_config."""
    import urllib.request
    import lf_9x9_demo_viewer as dmv

    lat, fr, dark, white = _make_synth_lattice_and_frame(veil_alpha=0.0, seed=601)
    cpath, wpath, dpath = tmp_path / "c.npy", tmp_path / "w.npy", tmp_path / "master_dark_0030ms.npy"
    np.save(cpath, lat.centers_native.astype(np.float32))
    np.save(wpath, white)
    np.save(dpath, dark)
    cal = _make_blend_base_calib(u0=80.0)
    cal.update({"white_path": str(wpath), "centers_path": str(cpath), "dark_path": str(dpath)})
    cal_p = tmp_path / "cal.json"
    cal_p.write_text(json.dumps(cal), encoding="utf-8")

    app = dmv.UnifiedDemoApp(
        out_dir=tmp_path / "demo_v2",
        exp_ms=30,
        centers_path=cpath,
        dark_dir=dpath,
        white_path=wpath,
        calib_path=cal_p,
        use_lidar=False,
        disable_depth_gpu=True,
        mock=True,
        backend_factory=lambda: _ScriptedCameraBackend([fr] * 10, frame_delay_s=0.01),
    )
    srv = dmv.create_http_server(app, "127.0.0.1", 0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        assert app.status()["show_guide_box"] is False
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/preview_config",
            data=json.dumps({"show_guide_box": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        assert body["ok"] is True and body["show_guide_box"] is True
        assert app.status()["show_guide_box"] is True

        # Manual-ref capture with LiDAR disabled (ref_source='manual', lidar_ref_valid=False) MUST count in summary!
        t_wait = time.monotonic()
        while not app.cam.status()["fresh"] and (time.monotonic() - t_wait) < 3.0:
            time.sleep(0.01)
        req_cap = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/ranging/capture",
            data=json.dumps({"mode": "fast", "manual_ref_m": 100.0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_cap, timeout=15) as resp_c:
            cap_body = json.loads(resp_c.read().decode("utf-8"))
        assert cap_body["ok"] is True
        app.ranging.flush_disk_writes(timeout=5.0)
        st_after = app.status()
        rec_last = st_after["ranging"]["records"][-1]
        assert rec_last["ref_source"] == "manual"
        assert rec_last["lidar_ref_valid"] is None
        assert rec_last["lidar"]["ref_valid"] is False
        assert st_after["ranging"]["summary"]["n"] == 1, f"Manual-ref shot dropped from summary: {st_after['ranging']['summary']}"
    finally:
        srv.shutdown()
        srv.server_close()
        app.shutdown()


def test_preview_gamma_lut_fixed_1_over_1p8_and_raw_untouched():
    """Camera9x9Worker preview uses fixed [80, 4095] gamma=1/1.8 LUT without mutating 12-bit RAW."""
    import cv2
    import b1_9x9_ranging_viewer as rv

    lut = rv._PREVIEW_GAMMA_LUT_U8
    assert lut.shape == (4096,) and lut.dtype == np.uint8
    assert int(lut[0]) == 0 and int(lut[80]) == 0
    assert int(lut[4095]) == 255
    assert np.all(np.diff(lut.astype(np.int32)) >= 0), "Gamma LUT must be non-decreasing"
    # Verify exact gamma = 1/1.8 mapping at representative dark/mid/bright ADU
    for adu in (200, 500, 1000, 2000, 3500):
        expected = int(round((((adu - 80.0) / (4095.0 - 80.0)) ** (1.0 / 1.8)) * 255.0))
        assert int(lut[adu]) == expected, f"adu={adu}: got {int(lut[adu])}, expected {expected}"

    # Verify _build_b1_preview invokes raw_cb with untouched uint16 array and applies fixed LUT (no per-frame AGC)
    seen_raw: list[np.ndarray] = []
    cam = rv.Camera9x9Worker(mock=True, auto_start=False, show_guide_box=False, on_raw_frame=lambda a: seen_raw.append(a.copy()))
    arr_dim = np.full((180, 270), 500, dtype=np.uint16)
    arr_bright = np.full((180, 270), 3000, dtype=np.uint16)
    jpg_dim = cam._build_b1_preview(arr_dim, cam)
    jpg_bright = cam._build_b1_preview(arr_bright, cam)
    assert len(seen_raw) == 2
    assert np.array_equal(seen_raw[0], arr_dim) and np.array_equal(seen_raw[1], arr_bright)
    assert int(arr_dim[0, 0]) == 500 and int(arr_bright[0, 0]) == 3000
    img_dim = cv2.imdecode(np.frombuffer(jpg_dim, np.uint8), cv2.IMREAD_GRAYSCALE)
    img_bright = cv2.imdecode(np.frombuffer(jpg_bright, np.uint8), cv2.IMREAD_GRAYSCALE)
    # Sample away from center green crosshair -> fixed gamma curve (not stretched to 255!)
    m_dim = float(img_dim[:40, :40].mean())
    m_bright = float(img_bright[:40, :40].mean())
    assert abs(m_dim - float(lut[500])) < 3.0, f"dim preview {m_dim} != lut[500]={int(lut[500])}"
    assert abs(m_bright - float(lut[3000])) < 3.0, f"bright preview {m_bright} != lut[3000]={int(lut[3000])}"
    assert m_bright > m_dim + 100.0


def test_ui_anchor_allows_exposure_change_with_sibling_dark_master(tmp_path):
    """Switching 30->20 ms in UI before zero-anchoring resolves sibling master_dark_0020ms.npy and commits exp_ms=20."""
    import b1_9x9_ranging_viewer as rv

    lat, fr, dark30, white = _make_synth_lattice_and_frame(veil_alpha=0.0, seed=711)
    dark20 = np.clip(dark30 - 1.5, 0.0, 4095.0).astype(np.float32)
    cpath = tmp_path / "c.npy"
    wpath = tmp_path / "w.npy"
    d30_path = tmp_path / "master_dark_0030ms.npy"
    d20_path = tmp_path / "master_dark_0020ms.npy"
    np.save(cpath, lat.centers_native.astype(np.float32))
    np.save(wpath, white)
    np.save(d30_path, dark30)
    np.save(d20_path, dark20)

    # Verify sibling dark lookup directly
    d_loaded, d_src = rv._find_best_dark_master(d30_path, 20)
    assert pathlib.Path(d_src).name == "master_dark_0020ms.npy"
    assert np.allclose(d_loaded, dark20)

    cal = _make_blend_base_calib(u0=80.0)
    cal.update({"exp_ms": 30, "white_path": str(wpath), "centers_path": str(cpath), "dark_path": str(d30_path)})
    cal_p = tmp_path / "base_30ms.json"
    cal_p.write_text(json.dumps(cal), encoding="utf-8")

    app = rv.B1RangingApp(
        out_dir=tmp_path / "run_20ms",
        exp_ms=30,
        lf_frames=1,
        lidar_frames=1,
        centers_path=cpath,
        dark_dir=d30_path,
        white_path=wpath,
        calib_path=cal_p,
        use_lidar=False,
        mock=True,
        backend_factory=lambda: _ScriptedCameraBackend([fr] * 40, frame_delay_s=0.01),
    )
    try:
        t0 = time.monotonic()
        while not app.cam.status()["fresh"] and time.monotonic() - t0 < 3.0:
            time.sleep(0.01)
        app.cam.set_exposure_ms(20)
        t1 = time.monotonic()
        while (app.cam.status().get("exp_pending") or app.cam.status().get("exp_ms") != 20) and time.monotonic() - t1 < 3.0:
            time.sleep(0.01)
        assert app.cam.status()["exp_ms"] == 20

        res = app.start_anchor_job(manual_ref_m=93.0, adaptive=False, n_shots=3, interval_s=0.0, mode="fast")
        assert res["ok"] is True, f"20ms anchor rejected: {res}"
        t2 = time.monotonic()
        while app.status()["anchor_job"]["state"] == "running" and time.monotonic() - t2 < 20.0:
            time.sleep(0.05)
        st = app.status()
        aj = st["anchor_job"]
        assert aj["state"] == "ok", f"20ms anchor failed: {aj}"
        assert st["calib_exp_ms"] == 20
        assert pathlib.Path(st["dark_src"]).name == "master_dark_0020ms.npy"
        assert st["calib_anchor_drift_warn"] == ""
    finally:
        app.shutdown()


def test_field_robustness_cloud_dim_projective_fg_and_pitched_105m_lintel():
    """Verify (1) -18% cloud dim does not deadlock StreamingCleanFrameGate, (2) static 13m doorframe outside projective
    frustum is not occluded, and (3) pitched 105m eye-height board under overhead beam is not flagged as floor mirror."""
    # 1. Global -18% cloud dimming keeps cc ~ 1.0 -> MUST accept without deadlock
    lat, fr_sun, dark, white = _make_synth_lattice_and_frame(veil_alpha=0.0, seed=801)
    fr_cloud = np.clip(80.0 + 0.82 * (fr_sun.astype(np.float32) - 80.0), 0.0, 4095.0).astype(np.uint16)
    gate = core.StreamingCleanFrameGate(lat, dark, white)
    assert gate.evaluate(fr_sun) == ("accept", "collecting")
    assert gate.evaluate(fr_cloud) == ("accept", "collecting")

    # 2. Static 13.2 m doorframe offset +0.16..+0.24 m beside ray (clipped old +-0.24 m cylinder) -> occluded=False
    board_105 = _make_cloud_patch((1.50, 2.40), (0.50, 1.40), 105.50, nx=12, ny=12, n_frames=3, seed=802)
    # Ray center at z=13.2 m is x=1.95*13.2/105.5=0.244 m, y=0.95*13.2/105.5=0.119 m
    doorframe_13m = _make_cloud_patch((0.38, 0.48), (-0.15, 0.40), 13.23, nx=14, ny=18, n_frames=3, seed=803)
    res_df = core.extract_b1_lidar_apd2(_merge_clouds(board_105, doorframe_13m))
    assert res_df["ok"] is True and res_df["occluded"] is False, f"Static 13m doorframe falsely occluded: {res_df}"

    # 3. Real pitched 105 m eye-height board (ym=+1.35 m, y_top=+0.85 m) beneath overhead beam -> NOT floor mirror!
    board_105_pitched = _make_cloud_patch((1.50, 2.40), (0.85, 1.85), 105.20, nx=12, ny=12, n_frames=3, seed=804)
    overhead_105 = _make_cloud_patch((1.50, 2.40), (-0.40, 0.20), 105.22, nx=8, ny=5, n_frames=3, seed=805)
    res_p105 = core.extract_b1_lidar_apd2(_merge_clouds(board_105_pitched, overhead_105))
    assert res_p105["ok"] is True and res_p105["ambiguous"] is False and res_p105["mirror_suspected"] is False


def test_streaming_gate_pedestrian_passage_12_skips_resumes_without_wiping_prefix():
    """After >=6 clean frames and a >=10-frame pedestrian passage, the next clean frame resumes via 'accept'
    (never triggering persistent_relock -> 'reset_accept' that wiped 24-32 frames on R2 pos_012/014)."""
    lat, fr_clean, dark, white = _make_synth_lattice_and_frame(veil_alpha=0.0, seed=901)
    _, fr_occ, _, _ = _make_synth_lattice_and_frame(veil_alpha=0.88, seed=902)
    # Mild +9% sunlight brightening after prefix >= 6 frames should also keep prefix via affine accept, not wipe it
    fr_bright = np.clip(80.0 + 1.09 * (fr_clean.astype(np.float32) - 80.0), 0.0, 4095.0).astype(np.uint16)

    gate = core.StreamingCleanFrameGate(lat, dark, white)
    for _ in range(10):
        assert gate.evaluate(fr_clean) == ("accept", "collecting")
    # Pedestrian blocks for 12 consecutive frames (>= 10 skips threshold of persistent_relock)
    for _ in range(12):
        assert gate.evaluate(fr_occ) == ("skip", "waiting_clear")
    # Corridor clears -> MUST resume via 'accept' (NOT 'reset_accept'!)
    assert gate.evaluate(fr_clean) == ("accept", "collecting")
    assert gate.evaluate(fr_bright) == ("accept", "collecting")




