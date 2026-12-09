"""Unified 9x9 Light-Field Far-Field Demo Viewer (Indicator 1.4 Ranging + Live Depth Map + Indicator 1.3 Perception Range).

Features:
  - Single shared MARS-6500 9x9 (SN: CFR24070002) + Titan M1-R LiDAR session with zero-reconnect 1-click tab switching:
      Tab 1 (深度测距): Live 9x9 center view + live/on-capture full-frame GPU pseudo-color depth map (V5_noDAv2_armG2)
                        + Indicator 1.4 precision target ranging, zero-anchoring, trend plot, and archival.
      Tab 2 (感知距离): Indicator 1.3 USAF-1951 digital refocusing MTF & perception range curve (>= 10 m) on the
                        exact same live camera/LiDAR stream without disconnecting or altering TEC setpoint.
  - Crash-isolated GPU depth preview worker (~4.8 FPS capable on P16Gen2 RTX 5000 Ada, default capped at 2.5 FPS):
      - Automatically pauses during burst capture so 10GigE acquisition and ranging are never delayed.
      - Fixed physical colorbar range prevents background color flicker when pedestrians walk across the corridor.
      - 1-click toggle between live depth streaming ("实时深度") and capture-only refresh ("仅采集出图").
  - Clean expert-facing UI: hides internal estimator/model names by default and tucks engineering tools (white field,
    zero-anchor, manual reference, CSV) into a 1-click collapsible panel.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import http.client
import json
import math
import os
import pathlib
import sys
import threading
import time
import traceback
from typing import Any, Callable
from urllib.parse import urlparse

# On Windows, PyTorch's c10.dll must be loaded on the main thread BEFORE OpenCV,
# Daheng GalaxySDK (GxIAPI.dll), and Neuvition LiDAR DLLs consume static TLS slots
# (otherwise lazy `import torch` inside a worker thread fails with WinError 1114).
if __name__ == "__main__" and "--mock" not in sys.argv and "--no-depth-gpu" not in sys.argv:
    try:
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        import torch as _preload_torch  # noqa: F401
    except Exception:
        pass

import cv2
import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if not (_HERE / "lf_common").is_dir():
    _REPO = _HERE.parent.parent
    if (_REPO / "lf_common").is_dir() and str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))

import b1_9x9_core as b1core  # noqa: E402
import b1_9x9_ranging_viewer as b1v  # noqa: E402
import lf_lidar_viewer as llv  # noqa: E402
import usaf_9x9_core as ucore  # noqa: E402
import usaf_9x9_mtf_viewer as usafv  # noqa: E402
from lf_common.camera import CameraBackend  # noqa: E402
from lf_common.viewer import (  # noqa: E402
    ThreadingHTTPServer,
    create_viewer_server,
    encode_jpg,
    send_bytes,
    send_html,
    send_jpg,
    send_json,
    stream_mjpg,
)

DEFAULT_MODEL_DIRS = [
    _HERE / "models" / "lfdisp_v5_nodav2_armg2",
    pathlib.Path(r"C:\Users\Thinkpad\lidar_tools\models\lfdisp_v5_nodav2_armg2"),
    pathlib.Path(r"D:\tmp_lfdisp_eval\v6_test"),
]
OFFS_9V_S1 = [
    (-2, 0), (-1, 0),
    (0, -2), (0, -1), (0, 0), (0, 1), (0, 2),
    (1, 0), (2, 0),
]
PREVIEW_W, PREVIEW_H = 800, 600


def _resolve_model_dir(explicit: str | pathlib.Path | None) -> pathlib.Path | None:
    cands = []
    if explicit:
        cands.append(pathlib.Path(explicit))
    cands.extend(DEFAULT_MODEL_DIRS)
    for d in cands:
        if (d / "hparams.yaml").is_file() and (d / "checkpoints" / "last.ckpt").is_file() and (d / "src").is_dir():
            return d
    return None


def _draw_colorbar(bgr: np.ndarray, *, label_near: str = "近", label_far: str = "远") -> np.ndarray:
    """Append a clean minimalist vertical turbo colorbar bar on the right margin."""
    h, w = bgr.shape[:2]
    bar_w = max(14, int(round(w * 0.022)))
    pad_r = max(10, int(round(w * 0.015)))
    pad_y = max(24, int(round(h * 0.08)))
    bar_h = max(60, h - 2 * pad_y)
    grad = np.linspace(255, 0, bar_h, dtype=np.uint8)[:, None]
    bar_bgr = cv2.applyColorMap(np.repeat(grad, bar_w, axis=1), cv2.COLORMAP_TURBO)
    x0 = w - pad_r - bar_w
    y0 = pad_y
    out = bgr.copy()
    # Semi-transparent dark backing pill
    overlay = out.copy()
    cv2.rectangle(overlay, (x0 - 5, y0 - 20), (x0 + bar_w + 5, y0 + bar_h + 20), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.45, out, 0.55, 0, out)
    out[y0 : y0 + bar_h, x0 : x0 + bar_w] = bar_bgr
    cv2.rectangle(out, (x0, y0), (x0 + bar_w - 1, y0 + bar_h - 1), (241, 245, 249), 1)
    # Near / Far ticks in clean English/ASCII or crisp arrows (cv2.putText ASCII safe)
    cv2.putText(out, "Near", (x0 - 4, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (248, 250, 252), 1, cv2.LINE_AA)
    cv2.putText(out, "Far", (x0 - 1, y0 + bar_h + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (248, 250, 252), 1, cv2.LINE_AA)
    return out


def _draw_target_overlay(bgr: np.ndarray, rec: dict[str, Any], orig_hw: tuple[int, int]) -> np.ndarray:
    """Draw a clean target ring and measured distance badge onto the rendered depth frame."""
    out = bgr.copy()
    h, w = out.shape[:2]
    oh, ow = orig_hw
    sx = w / max(float(ow), 1.0)
    sy = h / max(float(oh), 1.0)
    circ = rec.get("circle") or {}
    z_lf = rec.get("z_lf_m")
    if circ.get("ok") and circ.get("cx") is not None and circ.get("cy") is not None:
        cx = int(round(float(circ["cx"]) * sx))
        cy = int(round(float(circ["cy"]) * sy))
        rad = max(10, int(round(float(circ.get("r_in", 20.0)) * 0.5 * (sx + sy))))
        cv2.circle(out, (cx, cy), rad + 2, (15, 23, 42), 3, cv2.LINE_AA)
        cv2.circle(out, (cx, cy), rad + 2, (255, 255, 255), 1, cv2.LINE_AA)
        if z_lf is not None and math.isfinite(float(z_lf)):
            txt = f"{float(z_lf):.2f} m"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
            bx0 = max(10, min(w - tw - 22, cx - tw // 2 - 8))
            by0 = max(10, cy - rad - th - 20)
            if by0 < 12:
                by0 = min(h - th - 16, cy + rad + 12)
            ov = out.copy()
            cv2.rectangle(ov, (bx0, by0), (bx0 + tw + 16, by0 + th + 12), (15, 23, 42), -1)
            cv2.addWeighted(ov, 0.76, out, 0.24, 0, out)
            cv2.rectangle(out, (bx0, by0), (bx0 + tw + 16, by0 + th + 12), (248, 250, 252), 1)
            cv2.putText(out, txt, (bx0 + 8, by0 + th + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    return out


class LiveDepthEngine:
    """Independent GPU full-frame pseudo-color depth preview & shot renderer (V5_noDAv2_armG2)."""

    def __init__(
        self,
        *,
        model_dir: pathlib.Path | None = None,
        mock: bool = False,
        disable_gpu: bool = False,
        target_fps: float = 2.5,
        disp_vmin: float = -0.50,
        disp_vmax: float = 2.80,
        initial_mode: str = "live",
        is_paused_fn: Callable[[], bool] | None = None,
    ):
        self.model_dir = _resolve_model_dir(model_dir)
        self.mock = bool(mock)
        self.disable_gpu = bool(disable_gpu)
        self.target_fps = max(0.5, min(6.0, float(target_fps)))
        self.disp_vmin = float(disp_vmin)
        self.disp_vmax = float(disp_vmax)
        self._is_paused_fn = is_paused_fn

        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.stop_event = threading.Event()
        self._new_frame_ev = threading.Event()

        self.mode: str = initial_mode if initial_mode in ("live", "on_capture") else "live"
        self.blend_gray: bool = False
        self.ready: bool = False
        self.backend_kind: str = "init"
        self.last_error: str = ""
        self.last_ms: float = 0.0
        self.fps: float = 0.0
        self.frame_seq: int = 0
        self.latest_jpg: bytes = llv.make_placeholder_jpg(PREVIEW_W, PREVIEW_H, "Loading depth map...")

        self._pending_raw: np.ndarray | None = None
        self._optics_lock = threading.Lock()
        self._optics_dirty: bool = False
        self._lat: b1core.Lattice9x9 | None = None
        self._white_net: np.ndarray | None = None
        self._dark_f32: np.ndarray | float = 94.5
        self._gpu_ready_shape: tuple[int, int] | None = None

        # GPU state (initialized strictly inside worker thread or under _gpu_lock)
        self._gpu_lock = threading.Lock()
        self._torch: Any = None
        self._F: Any = None
        self._dev: Any = None
        self._model: Any = None
        self._vpos_t: Any = None
        self._grid_t: Any = None
        self._inv_gain_t: Any = None
        self._dark9_t: Any = None
        self._pad_info: tuple[int, int, int, int, int, int] = (0, 0, 775, 1035, 784, 1040)

        self._t_fps_hist: collections.deque[float] = collections.deque(maxlen=10)
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="lf-depth-gpu")
        self._thread.start()

    def set_mode(self, mode: str) -> str:
        m = "live" if str(mode) == "live" else "on_capture"
        with self.lock:
            self.mode = m
        if m == "live":
            self._new_frame_ev.set()
        return m

    def set_blend_gray(self, blend: bool) -> bool:
        b = bool(blend)
        with self.lock:
            self.blend_gray = b
        self._new_frame_ev.set()
        return b

    def update_optics(
        self,
        lat: b1core.Lattice9x9 | None,
        white_net: np.ndarray | None,
        dark_f32: np.ndarray | float,
    ) -> None:
        with self._optics_lock:
            self._lat = lat
            self._white_net = white_net
            self._dark_f32 = dark_f32
            self._optics_dirty = True

    def submit_raw_frame(self, raw_arr: np.ndarray) -> None:
        """Non-blocking callback from Camera9x9Worker preview thread (zero-copy newest-only slot)."""
        if self.stop_event.is_set():
            return
        with self.lock:
            if self.mode != "live":
                return
            self._pending_raw = raw_arr
        self._new_frame_ev.set()

    def _init_backend(self) -> None:
        if self.mock or self.disable_gpu or self.model_dir is None:
            with self.lock:
                self.backend_kind = "mock" if self.mock else "unavailable"
                self.ready = self.mock
                if not self.mock and self.model_dir is None:
                    self.last_error = "未找到深度模型权重目录"
                    self.latest_jpg = llv.make_placeholder_jpg(PREVIEW_W, PREVIEW_H, "Depth model not found")
                    self.frame_seq += 1
                    self.cond.notify_all()
            return
        try:
            import torch
            import torch.nn.functional as F
            from hydra.utils import instantiate
            from omegaconf import OmegaConf

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA 不可用")
            src_dir = str(self.model_dir / "src")
            if src_dir not in sys.path:
                sys.path.insert(0, src_dir)
            cfg = OmegaConf.load(str(self.model_dir / "hparams.yaml"))
            mcfg = OmegaConf.to_container(cfg.model, resolve=False)
            mcfg["viewspos"] = OmegaConf.to_container(cfg.viewspos, resolve=True)
            mcfg["mindisp"] = float(cfg.mindisp)
            mcfg["maxdisp"] = float(cfg.maxdisp)
            mcfg.setdefault("use_refine_head", False)

            ckpt = torch.load(str(self.model_dir / "checkpoints" / "last.ckpt"), map_location="cpu", weights_only=False)
            sd = ckpt.get("state_dict", ckpt)
            clean_sd = {
                k[len("model.") :].removeprefix("_orig_mod."): v
                for k, v in sd.items()
                if k.startswith("model.")
            }
            dev = torch.device("cuda:0")
            model = instantiate(OmegaConf.create(mcfg))
            model.load_state_dict(clean_sd, strict=False)
            model = model.eval().to(dev)
            vpos_t = torch.tensor([[float(a), float(b)] for a, b in OFFS_9V_S1], dtype=torch.float32, device=dev)[None]

            # Quick warmup pass so first real frame has no JIT stall
            with torch.inference_mode():
                dummy = torch.zeros((1, 9, 3, 784, 1040), dtype=torch.float32, device=dev)
                _ = model(dummy, vpos_t)
                torch.cuda.synchronize(dev)

            with self._gpu_lock:
                self._torch = torch
                self._F = F
                self._dev = dev
                self._model = model
                self._vpos_t = vpos_t

            with self.lock:
                self.backend_kind = "cuda"
                self.ready = True
                self.last_error = ""
                self.latest_jpg = llv.make_placeholder_jpg(PREVIEW_W, PREVIEW_H, "Depth engine ready")
                self.frame_seq += 1
                self.cond.notify_all()
        except Exception as exc:
            traceback.print_exc()
            with self.lock:
                self.backend_kind = "error"
                self.ready = False
                self.last_error = str(exc)
                self.latest_jpg = llv.make_placeholder_jpg(PREVIEW_W, PREVIEW_H, f"Depth init error: {exc}")
                self.frame_seq += 1
                self.cond.notify_all()

    def _ensure_gpu_grids_locked(self, raw_hw: tuple[int, int]) -> bool:
        """Build/refresh GPU 9-view grid_sample tensors when optics or raw shape changes."""
        with self._optics_lock:
            dirty = self._optics_dirty or (self._gpu_ready_shape != raw_hw)
            if not dirty and self._grid_t is not None:
                return True
            lat = self._lat
            white_net = self._white_net
            dark_f32 = self._dark_f32
            self._optics_dirty = False

        if lat is None:
            return False
        H_raw, W_raw = int(raw_hw[0]), int(raw_hw[1])
        H, W = int(lat.nr), int(lat.nc)
        th = ((H + 15) // 16) * 16
        tw = ((W + 15) // 16) * 16
        pt = (th - H) // 2
        pb = th - H - pt
        pl = (tw - W) // 2
        pr = tw - W - pl

        grids = []
        w9 = []
        d9 = []
        has_white = white_net is not None and white_net.shape == (H_raw, W_raw)
        has_dark_arr = isinstance(dark_f32, np.ndarray) and dark_f32.shape == (H_raw, W_raw)
        dark_scalar = float(dark_f32) if not has_dark_arr else 0.0

        for dv, du in OFFS_9V_S1:
            mx = (lat.cx + float(du * lat.ux_raw[0] + dv * lat.uy_raw[0])).astype(np.float32)
            my = (lat.cy + float(du * lat.ux_raw[1] + dv * lat.uy_raw[1])).astype(np.float32)
            if has_white:
                wv = cv2.remap(white_net, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            else:
                wv = np.ones((H, W), dtype=np.float32)
            w9.append(cv2.copyMakeBorder(wv, pt, pb, pl, pr, cv2.BORDER_REPLICATE))
            if has_dark_arr:
                dv_arr = cv2.remap(dark_f32.astype(np.float32, copy=False), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                d9.append(cv2.copyMakeBorder(dv_arr, pt, pb, pl, pr, cv2.BORDER_REPLICATE))
            else:
                d9.append(np.full((th, tw), dark_scalar, dtype=np.float32))
            mx_p = cv2.copyMakeBorder(mx, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
            my_p = cv2.copyMakeBorder(my, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
            gx = 2.0 * (mx_p / max(float(W_raw - 1), 1.0)) - 1.0
            gy = 2.0 * (my_p / max(float(H_raw - 1), 1.0)) - 1.0
            grids.append(np.stack([gx, gy], axis=-1))

        w9_arr = np.stack(w9, axis=0)
        pos = w9_arr[w9_arr > 0]
        w_scale = float(np.percentile(pos, 99.95)) if pos.size else 1.0
        gain = np.clip(w9_arr / (w_scale + 1e-6), 0.0, 1.0)
        inv_gain = (1.0 / np.maximum(np.maximum(gain, 0.5 * gain[4:5]), 1e-4)).astype(np.float32)

        torch = self._torch
        dev = self._dev
        self._inv_gain_t = torch.from_numpy(inv_gain).to(dev)
        self._dark9_t = torch.from_numpy(np.stack(d9, axis=0).astype(np.float32)).to(dev)
        self._grid_t = torch.from_numpy(np.stack(grids, axis=0).astype(np.float32)).to(dev)
        self._pad_info = (pt, pl, H, W, th, tw)
        self._gpu_ready_shape = raw_hw
        return True

    def _render_mock_depth(self, raw_arr: np.ndarray | None, blend_gray: bool) -> tuple[np.ndarray, tuple[int, int]]:
        """Realistic synthetic corridor pseudo-color depth frame for --mock UI verification."""
        h, w = PREVIEW_H, PREVIEW_W
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        # Corridor perspective depth field (near floor/left wall warm, far center hallway cool indigo)
        cx, cy = w * 0.52, h * 0.48
        rx = np.abs(xx - cx) / (w * 0.5)
        ry = np.maximum((yy - cy) / (h * 0.5), 0.0)
        disp = -0.32 + 2.35 * np.clip(np.maximum(rx * 1.05, ry * 1.15), 0.0, 1.0) ** 1.35
        # Left cabinet block
        disp[:, : int(w * 0.17)] = 2.25
        # Subtle B1 far target disc at center
        r_disc = np.hypot(xx - cx, yy - cy)
        disp[r_disc < 34] = -0.24
        # Gentle animated ripple to verify live streaming in mock mode
        phase = time.time() * 1.2
        px = int(w * (0.28 + 0.08 * math.sin(phase)))
        if abs(math.sin(phase * 0.5)) > 0.35:
            ped = ((xx - px) ** 2 / (22.0 ** 2) + (yy - h * 0.56) ** 2 / (95.0 ** 2)) <= 1.0
            disp[ped] = 1.45
        norm = np.clip((disp - self.disp_vmin) / max(self.disp_vmax - self.disp_vmin, 1e-4), 0.0, 1.0)
        u8 = (norm * 255.0).astype(np.uint8)
        bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
        if blend_gray and raw_arr is not None:
            g = cv2.resize(raw_arr, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
            g = np.clip((g - 80.0) / max(float(np.percentile(g, 99.5)) - 80.0, 1.0), 0.0, 1.0)
            g_u8 = (np.power(g, 1.0 / 2.2) * 255.0).astype(np.uint8)
            g_bgr = cv2.cvtColor(g_u8, cv2.COLOR_GRAY2BGR)
            bgr = cv2.addWeighted(bgr, 0.75, g_bgr, 0.25, 0)
        return _draw_colorbar(bgr), (h, w)

    def infer_depth_bgr(
        self,
        raw_arr: np.ndarray,
        *,
        blend_gray: bool | None = None,
        rec_overlay: dict[str, Any] | None = None,
    ) -> tuple[bytes, float]:
        """Run single-frame full-res depth inference and return (JPEG bytes, elapsed_ms)."""
        t0 = time.perf_counter()
        if blend_gray is None:
            with self.lock:
                blend_gray = self.blend_gray

        if self.mock:
            bgr, orig_hw = self._render_mock_depth(raw_arr, bool(blend_gray))
            if rec_overlay is not None:
                # In mock mode, circle coords are in lattice space (~60x80); remap gracefully
                with self._optics_lock:
                    lat = self._lat
                if lat is not None:
                    orig_hw = (int(lat.nr), int(lat.nc))
                bgr = _draw_target_overlay(bgr, rec_overlay, orig_hw)
            jpg = encode_jpg(bgr, quality=84)
            return jpg, round((time.perf_counter() - t0) * 1000.0, 1)

        with self._gpu_lock:
            if self._model is None or self._torch is None:
                raise RuntimeError(self.last_error or "深度模型未就绪")
            if not self._ensure_gpu_grids_locked((int(raw_arr.shape[0]), int(raw_arr.shape[1]))):
                raise RuntimeError("未就绪微透镜格点")
            torch = self._torch
            F = self._F
            dev = self._dev
            pt, pl, H, W, th, tw = self._pad_info

            with torch.inference_mode():
                r_gpu = torch.from_numpy(np.ascontiguousarray(raw_arr)).to(dev, non_blocking=True).to(torch.float32)[None, None]
                v9 = F.grid_sample(
                    r_gpu.expand(9, -1, -1, -1),
                    self._grid_t,
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=True,
                )[:, 0]
                v9 = torch.clamp((v9 - self._dark9_t) * self._inv_gain_t, min=0.0)
                div_v = torch.quantile(v9[4, ::4, ::4].reshape(-1), 0.995).clamp(min=1.0)
                x = torch.clamp(v9 / div_v, 0.0, 1.0)
                ctr_norm = x[4, pt : pt + H, pl : pl + W] if blend_gray else None
                x5 = x[None, :, None].expand(1, 9, 3, th, tw).contiguous()
                disp = self._model(x5, self._vpos_t)["disp"][0, 0, pt : pt + H, pl : pl + W]
                # Fixed physical disparity colorbar -> zero flicker when pedestrians cross
                norm = torch.clamp((disp - self.disp_vmin) / max(self.disp_vmax - self.disp_vmin, 1e-4), 0.0, 1.0)
                u8 = (norm * 255.0).to(torch.uint8).cpu().numpy()
                ctr_u8 = (
                    (torch.pow(ctr_norm.clamp(min=1e-6), 1.0 / 2.2) * 255.0).to(torch.uint8).cpu().numpy()
                    if ctr_norm is not None
                    else None
                )

        bgr_full = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
        if ctr_u8 is not None:
            g_bgr = cv2.cvtColor(ctr_u8, cv2.COLOR_GRAY2BGR)
            bgr_full = cv2.addWeighted(bgr_full, 0.74, g_bgr, 0.26, 0)
        bgr = cv2.resize(bgr_full, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA)
        if rec_overlay is not None:
            bgr = _draw_target_overlay(bgr, rec_overlay, (H, W))
        bgr = _draw_colorbar(bgr)
        jpg = encode_jpg(bgr, quality=85)
        return jpg, round((time.perf_counter() - t0) * 1000.0, 1)

    def _run_loop(self) -> None:
        self._init_backend()
        min_period = 1.0 / self.target_fps
        last_run = 0.0
        while not self.stop_event.is_set():
            self._new_frame_ev.wait(timeout=0.35)
            if self.stop_event.is_set():
                break
            self._new_frame_ev.clear()

            with self.lock:
                mode = self.mode
                ready = self.ready
                raw_arr = self._pending_raw
                self._pending_raw = None
            if not ready or mode != "live" or raw_arr is None:
                continue
            if self._is_paused_fn is not None and self._is_paused_fn():
                continue

            now = time.perf_counter()
            wait_s = min_period - (now - last_run)
            if wait_s > 0.005:
                self.stop_event.wait(timeout=min(wait_s, 0.25))
                if self.stop_event.is_set():
                    break
                if self._is_paused_fn is not None and self._is_paused_fn():
                    continue
                # Pick fresher frame if one arrived while pacing
                with self.lock:
                    if self._pending_raw is not None:
                        raw_arr = self._pending_raw
                        self._pending_raw = None

            try:
                jpg, ms = self.infer_depth_bgr(raw_arr)
                last_run = time.perf_counter()
                self._t_fps_hist.append(last_run)
                fps = 0.0
                if len(self._t_fps_hist) >= 2:
                    dt = self._t_fps_hist[-1] - self._t_fps_hist[0]
                    if dt > 1e-3:
                        fps = (len(self._t_fps_hist) - 1) / dt
                with self.lock:
                    self.latest_jpg = jpg
                    self.last_ms = ms
                    self.fps = round(fps, 1)
                    self.last_error = ""
                    self.frame_seq += 1
                    self.cond.notify_all()
            except Exception as exc:
                with self.lock:
                    self.last_error = str(exc)

    def status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "ready": bool(self.ready),
                "backend": self.backend_kind,
                "mode": self.mode,
                "blend_gray": bool(self.blend_gray),
                "fps": float(self.fps),
                "last_ms": float(self.last_ms),
                "error": self.last_error,
                "seq": int(self.frame_seq),
            }

    def shutdown(self) -> None:
        self.stop_event.set()
        self._new_frame_ev.set()
        with self.cond:
            self.cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)


def _classify_remote_url(url: str) -> str:
    u = str(url or "").strip().lower()
    if not u:
        return "none"
    if (
        u.startswith(("/mtx/", "whep://", "mtx://"))
        or "/whep" in u
        or ":8889/" in u
        or u.endswith(":8889")
    ):
        return "whep"
    if ("vdo.ninja" in u) or (
        u.startswith("https://")
        and not any(k in u for k in (".mjpg", ".mjpeg", "/video", "/mjpeg"))
    ):
        return "iframe"
    return "mjpeg"


class RemoteCamRelay:
    """Single-connection MJPEG pull relay with auto-reconnect and multi-browser fan-out.

    Avoids DroidCam/IP-Webcam single-client lockouts on F5 refresh or multi-window viewing.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.stop_event = threading.Event()
        self._wake_ev = threading.Event()
        self._url: str = ""
        self._enabled: bool = False
        self._gen: int = 0
        self.connected: bool = False
        self.last_error: str = ""
        self.frame_seq: int = 0
        self.latest_jpg: bytes = llv.make_placeholder_jpg(PREVIEW_W, PREVIEW_H, "Connecting remote cam...")
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="remote-cam-relay")
        self._thread.start()

    def configure(self, url: str, enabled: bool) -> None:
        with self.lock:
            changed = (self._url != url) or (self._enabled != enabled)
            self._url = url
            self._enabled = enabled
            if changed:
                self._gen += 1
                self.connected = False
                self.last_error = ""
                if enabled and url:
                    self.latest_jpg = llv.make_placeholder_jpg(PREVIEW_W, PREVIEW_H, "Connecting remote cam...")
                    self.frame_seq += 1
                    self.cond.notify_all()
        self._wake_ev.set()

    def _run_loop(self) -> None:
        import urllib.request

        while not self.stop_event.is_set():
            with self.lock:
                url = self._url
                enabled = self._enabled
                gen = self._gen
            is_mjpeg = bool(enabled and url and _classify_remote_url(url) == "mjpeg")
            if not is_mjpeg:
                self._wake_ev.wait(timeout=0.5)
                self._wake_ev.clear()
                continue

            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=10) as resp:
                    buf = bytearray()
                    with self.lock:
                        self.connected = True
                        self.last_error = ""
                    while not self.stop_event.is_set():
                        with self.lock:
                            if self._gen != gen or not self._enabled:
                                break
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        buf.extend(chunk)
                        # Extract all complete JPEG frames (FFD8 .. FFD9) from buffer
                        while True:
                            soi = buf.find(b"\xff\xd8")
                            if soi < 0:
                                if len(buf) > 65536:
                                    del buf[:-2]
                                break
                            eoi = buf.find(b"\xff\xd9", soi + 2)
                            if eoi < 0:
                                if soi > 0:
                                    del buf[:soi]
                                if len(buf) > 4_000_000:
                                    buf.clear()
                                break
                            jpg = bytes(buf[soi : eoi + 2])
                            del buf[: eoi + 2]
                            with self.lock:
                                self.latest_jpg = jpg
                                self.frame_seq += 1
                                self.cond.notify_all()
            except Exception as exc:
                with self.lock:
                    self.connected = False
                    self.last_error = str(exc)
                self.stop_event.wait(timeout=1.5)

    def status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "connected": bool(self.connected),
                "seq": int(self.frame_seq),
                "error": self.last_error,
            }

    def shutdown(self) -> None:
        self.stop_event.set()
        self._wake_ev.set()
        with self.cond:
            self.cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


class LiveLidarProbe:
    """Lightweight 3-frame rolling-window Board-1 LiDAR distance probe for target placement."""

    def __init__(
        self,
        lidar: Any,
        *,
        window_frames: int = 3,
        min_period_s: float = 0.55,
        is_paused_fn: Callable[[], bool] | None = None,
    ):
        self.lidar = lidar
        self.window_frames = max(1, int(window_frames))
        self.min_period_s = max(0.25, float(min_period_s))
        self._is_paused_fn = is_paused_fn
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self._state: dict[str, Any] = {
            "ok": False,
            "z_m": None,
            "n_pts": 0,
            "occluded": False,
            "frames": 0,
            "reason": "init",
            "updated_unix": 0.0,
        }
        self._thread: threading.Thread | None = None
        if lidar is not None and hasattr(lidar, "raw_cond"):
            self._thread = threading.Thread(target=self._run_loop, daemon=True, name="live-lidar-probe")
            self._thread.start()

    def _run_loop(self) -> None:
        ring: collections.deque[tuple[int, bytes]] = collections.deque(maxlen=self.window_frames)
        last_seq = -1
        last_eval_seq = -1
        last_eval_t = 0.0
        while not self.stop_event.is_set():
            if self._is_paused_fn is not None and self._is_paused_fn():
                self.stop_event.wait(timeout=0.3)
                continue
            buf: bytes | None = None
            seq = last_seq
            try:
                if not bool(self.lidar.status().get("scanning")):
                    self.stop_event.wait(timeout=0.5)
                    continue
                with self.lidar.raw_cond:
                    seq = int(getattr(self.lidar, "latest_raw_seq", 0))
                    buf = getattr(self.lidar, "latest_raw_buf", None)
            except Exception:
                self.stop_event.wait(timeout=0.5)
                continue

            if buf is not None and seq != last_seq:
                ring.append((seq, buf))
                last_seq = seq

            now = time.monotonic()
            if not ring or last_seq == last_eval_seq or (now - last_eval_t) < self.min_period_s:
                self.stop_event.wait(timeout=0.22)
                continue

            last_eval_seq = last_seq
            last_eval_t = now
            try:
                chunks = []
                fidxs = []
                for fi, (_s, b) in enumerate(ring):
                    arr_p = np.frombuffer(b, dtype=llv.NEUV_DTYPE)
                    v = arr_p["z"] > 0
                    sub_p = arr_p[v]
                    if len(sub_p):
                        chunks.append(sub_p)
                        fidxs.append(np.full(len(sub_p), fi, dtype=np.int16))
                if chunks:
                    all_p = np.concatenate(chunks)
                    all_fi = np.concatenate(fidxs)
                    pts_dict = {
                        "x_mm": all_p["x"].astype(np.int32),
                        "y_mm": all_p["y"].astype(np.int32),
                        "z_mm": all_p["z"].astype(np.int32),
                        "row": all_p["row"].astype(np.uint16),
                        "col": all_p["col"].astype(np.uint16),
                        "intensity": all_p["intensity"].astype(np.uint8),
                        "apd_id": all_p["apd_id"].astype(np.uint8),
                        "frame_idx": all_fi,
                    }
                    res = b1core.extract_b1_lidar_apd2(pts_dict)
                else:
                    res = {"ok": False, "reason": "empty", "occluded": False}
                with self.lock:
                    self._state = {
                        "ok": bool(res.get("ok")),
                        "z_m": float(res["z_apd2_m"]) if res.get("ok") and res.get("z_apd2_m") is not None else None,
                        "n_pts": int(res.get("n_pts_apd2") or 0),
                        "occluded": bool(res.get("occluded")),
                        "ambiguous": bool(res.get("ambiguous")),
                        "ambiguous_reason": str(res.get("ambiguous_reason") or ""),
                        "frames": len(ring),
                        "reason": str(res.get("reason") or ""),
                        "updated_unix": time.time(),
                    }
            except Exception as exc:
                with self.lock:
                    self._state["ok"] = False
                    self._state["z_m"] = None
                    self._state["reason"] = f"probe_err:{exc}"
                    self._state["updated_unix"] = time.time()

    def status(self) -> dict[str, Any]:
        with self.lock:
            out = dict(self._state)
        u = float(out.get("updated_unix") or 0.0)
        out["age_s"] = round(max(0.0, time.time() - u), 2) if u > 0.0 else None
        return out

    def shutdown(self) -> None:
        self.stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)


class UnifiedDemoApp:
    """Fuses Indicator 1.4 Ranging + Live GPU Depth Preview + Indicator 1.3 USAF MTF Perception on 1 shared rig."""

    def __init__(
        self,
        *,
        out_dir: pathlib.Path,
        usaf_out_dir: pathlib.Path | None = None,
        exp_ms: int = 30,
        lidar_frames: int = 3,
        lidar_power: int = 45,
        centers_path: pathlib.Path | None = None,
        dark_dir: pathlib.Path | None = None,
        white_path: pathlib.Path | None = None,
        calib_path: pathlib.Path | None = None,
        spec_path: pathlib.Path | None = None,
        tmpl_path: pathlib.Path | None = None,
        model_dir: pathlib.Path | None = None,
        ranging_mode: str = "smart_steady",
        usaf_mode: str = "fast",
        depth_mode: str = "live",
        depth_fps: float = 2.5,
        disp_vmin: float = -0.50,
        disp_vmax: float = 2.80,
        remote_cam_url: str = "",
        demo_clean: bool = True,
        use_lidar: bool = True,
        disable_depth_gpu: bool = False,
        mock: bool = False,
        backend_factory: Callable[[], CameraBackend] | None = None,
    ):
        self.out_dir = pathlib.Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.usaf_out_dir = pathlib.Path(usaf_out_dir) if usaf_out_dir else (self.out_dir / "perception_13")
        self.usaf_out_dir.mkdir(parents=True, exist_ok=True)
        self.demo_clean = bool(demo_clean)
        self.mock = bool(mock)
        self._ui_lock = threading.Lock()
        self.active_tab: str = "ranging"
        self.remote_cam_url: str = str(remote_cam_url or "").strip()
        self.remote_cam_enabled: bool = bool(self.remote_cam_url)

        self.cap_lock = threading.Lock()
        self._depth_shot_lock = threading.Lock()
        self._depth_shot_cache: collections.OrderedDict[str, bytes] = collections.OrderedDict()

        # 1. Construct Indicator 1.4 B1 Ranging App (owns shared camera + LiDAR)
        self.ranging = b1v.B1RangingApp(
            out_dir=self.out_dir,
            exp_ms=exp_ms,
            lidar_frames=lidar_frames,
            lidar_power=lidar_power,
            centers_path=centers_path,
            dark_dir=dark_dir,
            white_path=white_path,
            calib_path=calib_path,
            eval_mode=False,
            default_mode=ranging_mode,
            use_lidar=use_lidar,
            mock=mock,
            backend_factory=backend_factory,
            shared_cap_lock=self.cap_lock,
            on_shot_complete=self._on_ranging_shot_complete,
        )
        self.cam = self.ranging.cam
        self.lidar = self.ranging.lidar

        # 2. Construct Indicator 1.3 USAF Perception App sharing the EXACT SAME camera, LiDAR, and cap_lock
        self.perception = usafv.UsafMtfApp(
            out_dir=self.usaf_out_dir,
            exp_ms=exp_ms,
            lidar_frames=lidar_frames,
            lidar_power=lidar_power,
            centers_path=self.ranging.centers_path if self.ranging.centers_path.is_file() else centers_path,
            dark_dir=self.ranging.dark_dir,
            white_path=self.ranging.white_path if (self.ranging.white_path and self.ranging.white_path.is_file()) else white_path,
            calib_path=self.ranging.calib_path,
            spec_path=spec_path,
            tmpl_path=tmpl_path,
            eval_mode=False,
            default_mode=usaf_mode,
            use_lidar=use_lidar,
            mock=mock,
            shared_cam=self.cam,
            shared_lidar=self.lidar,
            shared_cap_lock=self.cap_lock,
        )
        # Keep optical references tightly synced from ranging app
        self._sync_shared_optics()

        # 3. Construct Live GPU Depth Engine (auto-pauses on perception tab or during burst capture)
        self.depth = LiveDepthEngine(
            model_dir=model_dir,
            mock=mock,
            disable_gpu=disable_depth_gpu,
            target_fps=depth_fps,
            disp_vmin=disp_vmin,
            disp_vmax=disp_vmax,
            initial_mode=depth_mode,
            is_paused_fn=self._is_depth_paused,
        )
        self.depth.update_optics(self.ranging.lat, self.ranging.white_net_f32, self.ranging.dark_f32)
        if self.cam is not None:
            self.cam.set_show_guide_box(False)
            self.cam.set_on_raw_frame(self.depth.submit_raw_frame)

        # 4. Single-connection MJPEG fan-out relay for optional remote target camera (e.g. DroidCam over Tailscale)
        self.remote_relay = RemoteCamRelay()
        if self.remote_cam_enabled and self.remote_cam_url:
            self.remote_relay.configure(self.remote_cam_url, True)

        # 5. Rolling 3-frame live LiDAR target probe (placement aid inside engineering drawer; yields during capture)
        self.live_lidar = LiveLidarProbe(
            self.lidar,
            window_frames=3,
            min_period_s=0.55,
            is_paused_fn=self._is_capture_busy,
        )

    def _is_capture_busy(self) -> bool:
        return bool(self.ranging.busy or self.perception.busy or self.ranging.is_anchor_job_running())

    def _is_depth_paused(self) -> bool:
        with self._ui_lock:
            on_perception = self.active_tab != "ranging"
        return bool(on_perception or self.ranging.busy or self.perception.busy or self.ranging.is_anchor_job_running())

    def set_active_tab(self, tab: str) -> str:
        t = "perception" if str(tab) == "perception" else "ranging"
        with self._ui_lock:
            self.active_tab = t
        if t == "ranging":
            self.depth._new_frame_ev.set()
        return t

    def set_remote_cam(self, url: str | None = None, enabled: bool | None = None) -> dict[str, Any]:
        with self._ui_lock:
            if url is not None:
                self.remote_cam_url = str(url).strip()
            if enabled is not None:
                self.remote_cam_enabled = bool(enabled) and bool(self.remote_cam_url)
            elif url is not None:
                self.remote_cam_enabled = bool(self.remote_cam_url)
            cur_url = self.remote_cam_url
            cur_en = self.remote_cam_enabled
        self.remote_relay.configure(cur_url, cur_en)
        return {"url": cur_url, "enabled": cur_en}

    def _sync_shared_optics(self) -> None:
        if self.ranging.lat is not None:
            self.perception.lat = self.ranging.lat
            self.perception.centers_path = self.ranging.centers_path
            self.perception.centers_calibrated = self.ranging.centers_path.is_file()
        if self.ranging.white_net_f32 is not None:
            self.perception.white_net_f32 = self.ranging.white_net_f32
            self.perception.white_path = self.ranging.white_path
        if self.ranging.calib is not None:
            self.perception.calib = self.ranging.calib
            self.perception.calib_path = self.ranging.calib_path

    def _on_ranging_shot_complete(self, st_id: str, save_frames: list[np.ndarray], rec: dict[str, Any]) -> None:
        """Render & cache frozen full-frame pseudo-color depth image for the completed ranging shot."""
        if not save_frames:
            return
        # Always use single middle frame (no multi-frame pedestrian ghosting!)
        mid_frame = save_frames[len(save_frames) // 2]
        if not self.depth.ready and not self.mock:
            return
        try:
            # Refresh dark master if exposure changed
            exp_ms = int(rec.get("exp_ms") or round(self.cam.exp_ms))
            dark_f32, _ = self.ranging._get_dark_cached(exp_ms)
            self.depth.update_optics(self.ranging.lat, self.ranging.white_net_f32, dark_f32)
            jpg, _ = self.depth.infer_depth_bgr(mid_frame, rec_overlay=rec)
            with self._depth_shot_lock:
                self._depth_shot_cache[st_id] = jpg
                while len(self._depth_shot_cache) > 24:
                    self._depth_shot_cache.popitem(last=False)
            # Persist best-effort once station dir exists
            st_dir = self.out_dir / st_id
            if st_dir.is_dir():
                (st_dir / "depth_overlay.jpg").write_bytes(jpg)
        except Exception:
            traceback.print_exc()

    def get_ranging_depth_shot(self, st_id: str) -> bytes | None:
        with self._depth_shot_lock:
            cached = self._depth_shot_cache.get(st_id)
        if cached is not None:
            st_dir = self.out_dir / st_id
            dp = st_dir / "depth_overlay.jpg"
            if st_dir.is_dir() and not dp.is_file():
                try:
                    dp.write_bytes(cached)
                except OSError:
                    pass
            return cached
        dp = self.out_dir / st_id / "depth_overlay.jpg"
        if dp.is_file():
            return dp.read_bytes()
        # Fallback: lazily synthesize depth image from archived lf_00.tiff if present
        st_dir = self.out_dir / st_id
        for fn in ("lf_01.tiff", "lf_00.tiff"):
            tp = st_dir / fn
            if tp.is_file() and (self.depth.ready or self.mock):
                try:
                    import tifffile
                    raw = tifffile.imread(str(tp))
                    mp = st_dir / "meta.json"
                    rec = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
                    jpg, _ = self.depth.infer_depth_bgr(raw, rec_overlay=rec)
                    dp.write_bytes(jpg)
                    with self._depth_shot_lock:
                        self._depth_shot_cache[st_id] = jpg
                    return jpg
                except Exception:
                    break
        # Final fallback to standard grayscale shot overlay
        sp = st_dir / "shot_overlay.jpg"
        return sp.read_bytes() if sp.is_file() else None

    def capture_white_shared(self, n_frames: int = 5, *, allow_overwrite: bool = False) -> dict[str, Any]:
        res = self.ranging.capture_white_field(n_frames=n_frames, allow_overwrite=allow_overwrite)
        if res.get("ok"):
            self._sync_shared_optics()
            self.depth.update_optics(self.ranging.lat, self.ranging.white_net_f32, self.ranging.dark_f32)
        return res

    def set_exposure_shared(self, exp_ms: int) -> dict[str, Any]:
        if not self.cap_lock.acquire(blocking=False):
            return {"ok": False, "error": "采集中，请稍候"}
        try:
            if self.ranging.is_anchor_job_running():
                return {"ok": False, "error": "锚定中"}
            if self.cam is not None:
                self.cam.set_exposure_ms(int(exp_ms))
            dark_f32, _ = self.ranging._get_dark_cached(int(exp_ms))
            self.depth.update_optics(self.ranging.lat, self.ranging.white_net_f32, dark_f32)
            return {"ok": True, "exp_ms": int(exp_ms)}
        finally:
            self.cap_lock.release()

    def status(self) -> dict[str, Any]:
        r_st = self.ranging.status()
        p_st = self.perception.status()
        d_st = self.depth.status()
        with self._ui_lock:
            act_tab = self.active_tab
            rem_cfg = {
                "url": self.remote_cam_url,
                "enabled": self.remote_cam_enabled,
                **self.remote_relay.status(),
            }
        lidar_st = dict(r_st.get("lidar", {}) or {})
        lidar_st["live_target"] = self.live_lidar.status()
        return {
            "demo_clean": self.demo_clean,
            "active_tab": act_tab,
            "show_guide_box": bool(self.cam.get_show_guide_box()) if self.cam is not None else False,
            "remote_cam": rem_cfg,
            "busy": bool(r_st.get("busy") or p_st.get("busy")),
            "cam": r_st.get("cam", {}),
            "lidar": lidar_st,
            "depth": d_st,
            "ranging": r_st,
            "perception": p_st,
        }

    def shutdown(self) -> tuple[bool, str]:
        if self.cam is not None:
            self.cam.set_on_raw_frame(None)
        self.live_lidar.shutdown()
        self.remote_relay.shutdown()
        self.depth.shutdown()
        self.perception.shutdown()
        return self.ranging.shutdown()


# =============================================================================
# Clean Unified 70-inch Wall Demo Frontend V2 (Indicator 1.4 + Depth + Indicator 1.3)
# =============================================================================
HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>光场远距感知与测距系统</title>
<style>
:root{font-family:"Segoe UI","Microsoft YaHei",sans-serif;background:#f3f6fb;color:#0f172a}
*{box-sizing:border-box}
body{margin:0;padding:10px 18px}
main{max-width:1520px;margin:0 auto}
header{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:10px;background:#fff;border:1px solid #d7e0ea;border-radius:14px;padding:8px 16px;box-shadow:0 1px 2px rgba(15,23,42,.04);flex-wrap:wrap}
.head-l{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
h1{margin:0;font-size:22px;font-weight:800;letter-spacing:.3px;color:#0f172a}
.tabs{display:inline-flex;background:#eef2f7;border:1px solid #d7e0ea;border-radius:11px;padding:3px;gap:3px}
.tab{border:none;background:transparent;color:#475569;font-size:16px;font-weight:700;padding:6px 18px;border-radius:8px;cursor:pointer;transition:all .15s}
.tab:hover{color:#0f172a;background:rgba(255,255,255,.7)}
.tab.active-r{background:#2563eb;color:#fff;box-shadow:0 1px 3px rgba(37,99,235,.28)}
.tab.active-p{background:#0d9488;color:#fff;box-shadow:0 1px 3px rgba(13,148,136,.28)}
.pill{display:inline-flex;align-items:center;gap:6px;padding:5px 13px;border-radius:999px;font-size:14px;font-weight:700;background:#eef2f7;color:#334155;border:1px solid #d7e0ea}
.pill.ok{background:#ecfdf5;color:#15803d;border-color:#a7f3d0}
.pill.busy{background:#eff6ff;color:#1d4ed8;border-color:#bfdbfe}
.pill.bad{background:#fef2f2;color:#b91c1c;border-color:#fecaca}
.pill.warn{background:#fffbeb;color:#b45309;border-color:#fde68a}
.sdot{width:8px;height:8px;border-radius:50%;background:#94a3b8;display:inline-block}
.pill.ok .sdot{background:#22c55e}
.pill.busy .sdot{background:#2563eb;animation:pulseDot 1.2s ease-in-out infinite}
.pill.warn .sdot{background:#f59e0b}
.pill.bad .sdot{background:#ef4444}
@keyframes pulseDot{0%,100%{opacity:1}50%{opacity:.35}}
.clock{font-family:Consolas,"Cascadia Mono",monospace;font-size:17px;font-weight:700;color:#475569;padding:4px 8px;letter-spacing:.5px;font-variant-numeric:tabular-nums}
.head-r{display:flex;align-items:center;gap:10px}
.gear-btn{width:34px;height:34px;border-radius:9px;border:1px solid transparent;background:transparent;color:#475569;font-size:19px;line-height:1;padding:0;display:inline-flex;align-items:center;justify-content:center;cursor:pointer;opacity:.25;transition:opacity .18s,background .15s,border-color .15s}
.gear-btn:hover,.gear-btn.open{opacity:1;background:#f1f5f9;border-color:#cbd5e1;color:#0f172a}
.eng-drawer{display:flex;flex-direction:column;gap:8px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:12px;padding:10px 14px;margin:0 0 10px 0}
.eng-row{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.eng-tag{font-size:13px;font-weight:700;color:#64748b;background:#e2e8f0;padding:3px 9px;border-radius:7px}
.eng-hint{font-size:12px;color:#64748b}
.eng-drawer button,.eng-drawer .btn,.eng-drawer select,.eng-drawer input{font-size:13px;padding:6px 10px;border-radius:8px}
.eng-drawer .pill{font-size:13px;padding:4px 10px}
.anchor-bar{display:flex;align-items:center;justify-content:space-between;gap:14px;border-radius:12px;padding:8px 16px;margin:0 0 10px 0;font-size:15px;font-weight:600;border:1px solid #cbd5e1;background:#fff;color:#1f2937}
.anchor-bar.run{background:#eff6ff;border-color:#93c5fd;color:#1e40af}
.anchor-bar.ok{background:#f0fdf4;border-color:#86efac;color:#166534}
.anchor-bar.bad{background:#fef2f2;border-color:#fca5a5;color:#991b1b}
.anchor-bar.warn{background:#fffbeb;border-color:#fcd34d;color:#92400e}
.anchor-l{display:flex;align-items:center;gap:10px;white-space:nowrap}
.anchor-r{display:flex;align-items:center;gap:10px;font-family:Consolas,"Cascadia Mono",monospace;font-size:14px;font-weight:600}
.dots{display:inline-flex;gap:5px;align-items:center}
.dot{width:10px;height:10px;border-radius:50%;background:#bfdbfe;border:1px solid #60a5fa}
.dot.done{background:#2563eb;border-color:#1d4ed8}
.dot.cur{background:#60a5fa;border-color:#1d4ed8;box-shadow:0 0 0 2px #dbeafe}
.views{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:12px}
.views.with-remote{grid-template-columns:1fr 1fr 1fr}
.card{background:#fff;border:1px solid #d7e0ea;border-radius:14px;overflow:hidden;box-shadow:0 1px 3px rgba(15,23,42,.05);padding:6px}
.frame{position:relative;width:100%;height:336px;background:#0b1220;border-radius:10px;overflow:hidden;display:flex;align-items:center;justify-content:center;cursor:pointer}
.frame.click-hint{cursor:crosshair}
.frame img,.frame video,.frame iframe{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;border:0}
.frame video.cover,.frame img.cover{object-fit:cover}
.frame img:not([src]){display:none}
.remote-msg{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;padding:18px;text-align:center;color:#cbd5e1;font-size:15px;font-weight:600;z-index:2;pointer-events:none}
.vbadge{position:absolute;top:10px;left:10px;z-index:4;padding:4px 11px;border-radius:999px;font-size:13px;font-weight:700;background:rgba(15,23,42,.74);color:#f8fafc;backdrop-filter:blur(4px);display:inline-flex;align-items:center;gap:6px;pointer-events:none}
.vdot{width:8px;height:8px;border-radius:50%;background:#22c55e;box-shadow:0 0 0 2px rgba(34,197,94,.28);display:inline-block}
.vdot.idle{background:#94a3b8;box-shadow:none}
.focus-hint{position:absolute;right:10px;top:10px;z-index:4;background:rgba(15,23,42,.72);color:#f8fafc;font-size:12px;font-weight:600;padding:3px 9px;border-radius:999px;opacity:0;transition:opacity .18s;pointer-events:none;backdrop-filter:blur(4px)}
.frame:hover .focus-hint{opacity:1}
.hint-dot{position:absolute;width:18px;height:18px;border:2px solid #0d9488;border-radius:50%;transform:translate(-50%,-50%);pointer-events:none;box-shadow:0 0 0 2px rgba(255,255,255,.85);z-index:5}
button,.btn{font:inherit;font-size:15px;font-weight:600;border-radius:10px;border:1px solid #cbd5e1;background:#fff;color:#1f2937;padding:8px 14px;cursor:pointer;text-decoration:none;transition:background .12s,border-color .12s}
button:hover,.btn:hover{background:#eff6ff}
button:disabled{opacity:.45;cursor:not-allowed}
.seg-toggle{display:inline-flex;border:1px solid #cbd5e1;border-radius:8px;overflow:hidden;background:#fff}
.seg-toggle button{border:none;border-radius:0;padding:6px 11px;font-size:13px;font-weight:700;color:#475569;background:transparent}
.seg-toggle button.on{background:#1e293b;color:#fff}
.accent{color:#0f766e;border-color:#5eead4;background:#f0fdfa}
.accent:hover{background:#ccfbf1}
.danger{color:#b91c1c;border-color:#fecaca}
select,input{font:inherit;font-size:14px;border:1px solid #cbd5e1;border-radius:8px;padding:6px 10px;background:#fff;color:#111827;outline:none}
input{width:130px}
input:focus,select:focus{border-color:#2563eb}
.hero-row{display:grid;grid-template-columns:240px 1fr 1fr 1fr;gap:12px;align-items:stretch}
.hero-btn{position:relative;overflow:hidden;width:100%;min-height:86px;border-radius:14px;border:none;font-size:23px;font-weight:800;letter-spacing:.6px;color:#fff;cursor:pointer;display:flex;align-items:center;justify-content:center;box-shadow:0 4px 12px rgba(37,99,235,.22);transition:background .15s,transform .1s}
.hero-btn:active:not(:disabled){transform:scale(.99)}
.hero-btn:disabled{opacity:.92;cursor:not-allowed}
.hero-btn.r{background:#2563eb}
.hero-btn.r:hover:not(:disabled){background:#1d4ed8}
.hero-btn.p{background:#0d9488;box-shadow:0 4px 12px rgba(13,148,136,.22)}
.hero-btn.p:hover:not(:disabled){background:#0f766e}
.hero-prog{position:absolute;inset:0 auto 0 0;width:0%;background:rgba(15,23,42,.28);transition:width .22s ease;pointer-events:none}
.hero-prog.indet{width:100%!important;background:linear-gradient(90deg,rgba(255,255,255,0) 0%,rgba(255,255,255,.22) 50%,rgba(255,255,255,0) 100%);background-size:200% 100%;animation:heroShimmer 1.3s linear infinite}
@keyframes heroShimmer{0%{background-position:200% 0}100%{background-position:-200% 0}}
.hero-lbl{position:relative;z-index:2}
.metric{background:#fff;border:1px solid #d7e0ea;border-radius:14px;padding:12px 18px;display:flex;flex-direction:column;justify-content:space-between;box-shadow:0 1px 2px rgba(15,23,42,.04)}
.mlabel{font-size:15px;font-weight:700;color:#475569;margin-bottom:4px;display:flex;justify-content:space-between;align-items:center}
.mtag{font-size:12px;font-weight:700;padding:2px 9px;border-radius:999px;background:#f1f5f9;color:#475569}
.mtag.ok{background:#ecfdf5;color:#15803d}
.mtag.blue{background:#eff6ff;color:#1d4ed8}
.mtag.teal{background:#f0fdfa;color:#0f766e}
.mval-wrap{display:flex;align-items:baseline;gap:6px}
.mval{font-size:44px;font-weight:800;line-height:1.05;letter-spacing:-.6px;font-variant-numeric:tabular-nums;color:#0f172a}
.munit{font-size:18px;font-weight:600;color:#64748b}
.good{color:#15803d}.bad{color:#dc2626}.teal{color:#0f766e}.muted{color:#94a3b8}.neutral{color:#1e293b}
.summary{display:flex;align-items:center;justify-content:space-between;gap:18px;background:#fff;border:1px solid #d7e0ea;border-radius:14px;padding:10px 18px;margin-top:10px;font-size:17px;font-weight:700;color:#334155;box-shadow:0 1px 2px rgba(15,23,42,.04)}
.sum-items{display:flex;align-items:center;gap:26px;flex-wrap:wrap}
.sum-item span{margin-left:8px;font-size:20px;font-variant-numeric:tabular-nums}
.bottom{display:grid;grid-template-columns:1.18fr 1fr;gap:12px;margin-top:10px}
.plotbox{background:#fff;border:1px solid #d7e0ea;border-radius:14px;padding:10px 12px;height:212px;box-shadow:0 1px 2px rgba(15,23,42,.04)}
.plotbox svg{width:100%;height:100%}
.tablebox{background:#fff;border:1px solid #d7e0ea;border-radius:14px;overflow:auto;max-height:212px;box-shadow:0 1px 2px rgba(15,23,42,.04)}
table{width:100%;border-collapse:collapse;font-size:17px;font-variant-numeric:tabular-nums}
th{position:sticky;top:0;background:#f1f5f9;color:#475569;font-size:14px;font-weight:700;text-align:left;padding:9px 14px;border-bottom:1px solid #d7e0ea}
td{padding:9px 14px;border-bottom:1px solid #eef2f7;font-weight:600;color:#0f172a}
th.num,td.num{text-align:right}
tbody tr{cursor:pointer;transition:background .1s}
tbody tr:hover,tbody tr.sel{background:#eff6ff}
.err-inline{color:#b91c1c;font-size:13px;font-weight:600}
.focus-modal{position:fixed;inset:0;z-index:100;background:rgba(15,23,42,.86);backdrop-filter:blur(6px);display:flex;align-items:center;justify-content:center;padding:24px}
.focus-box{width:min(1160px,92vw);background:#0f172a;border:1px solid #334155;border-radius:16px;overflow:hidden;box-shadow:0 24px 60px rgba(0,0,0,.5)}
.focus-head{display:flex;align-items:center;justify-content:space-between;padding:10px 16px;border-bottom:1px solid #1e293b;color:#f8fafc;font-size:16px;font-weight:700}
.focus-head-l{display:flex;align-items:center;gap:8px}
.focus-close{background:#1e293b;color:#e2e8f0;border:1px solid #334155;border-radius:8px;padding:5px 12px;font-size:13px;font-weight:700;cursor:pointer}
.focus-close:hover{background:#334155}
.focus-stage{position:relative;width:100%;height:min(76vh,760px);background:#000;display:flex;align-items:center;justify-content:center}
.focus-stage img,.focus-stage video,.focus-stage iframe{max-width:100%;max-height:100%;width:100%;height:100%;object-fit:contain;border:0}
.hidden{display:none!important}
@media (max-width:1260px){
  body{padding:8px 12px}
  h1{font-size:19px}
  .tab{font-size:14px;padding:5px 13px}
  .clock{font-size:15px}
  .pill{font-size:13px;padding:4px 10px}
  .frame{height:290px}
  .hero-row{grid-template-columns:190px 1fr 1fr 1fr}
  .hero-btn{font-size:19px;min-height:76px}
  .mval{font-size:36px}
  .munit{font-size:16px}
  .plotbox,.tablebox{height:186px;max-height:186px}
  table{font-size:15px}
}
@media (max-width:1020px){
  .frame{height:245px}
  .views.with-remote{grid-template-columns:1fr 1fr}
  .hero-row{grid-template-columns:1fr 1fr}
  .bottom{grid-template-columns:1fr;gap:8px}
}
</style>
</head>
<body>
<main>
<header>
  <div class="head-l">
    <h1>光场远距感知与测距系统</h1>
    <div class="tabs" role="tablist">
      <button id="tabRanging" class="tab active-r" type="button">深度测距</button>
      <button id="tabPerception" class="tab" type="button">感知范围</button>
    </div>
    <span id="pill" class="pill"><span class="sdot"></span><span id="pillTxt">连接中</span></span>
  </div>
  <div class="head-r">
    <span id="clock" class="clock">--:--:--</span>
    <button id="btnEng" class="gear-btn" type="button" title="工程工具与调试设置">⚙</button>
  </div>
</header>

<section id="engDrawer" class="eng-drawer hidden">
  <div class="eng-row">
    <span class="eng-tag">工程工具</span>
    <span id="calibPill" class="pill hidden" title="当前生效测距标定模型与覆盖范围"></span>
    <span id="tempPill" class="pill hidden" title="相机传感器温度"></span>
    <span id="depthFpsPill" class="pill" title="全幅深度预览帧率">深度预览 —</span>
    <span id="liveLidarPill" class="pill" style="font-family:Consolas,'Cascadia Mono',monospace" title="最新3帧点云滑动窗口，仅作摆靶参考">实时雷达 —</span>
    <select id="expSel" title="相机曝光">
      <option value="10">10 ms</option>
      <option value="20">20 ms</option>
      <option value="30">30 ms</option>
      <option value="40">40 ms</option>
      <option value="50">50 ms</option>
      <option value="80">80 ms</option>
    </select>
    <button id="btnGuideBox" type="button" title="切换光场实时画面绿色瞄准方框">瞄准框：关</button>
    <button id="btnWhite" type="button">拍白场</button>
    <button id="btnAnchor" class="accent" type="button" disabled>零点锚定</button>
    <input id="manualRef" type="number" step="0.01" min="1" max="500" placeholder="手动参考(m)">
  </div>
  <div class="eng-row">
    <select id="modeSelR" title="测距采集模式">
      <option value="smart_steady" selected>测距：智能稳态 (≥15s)</option>
      <option value="steady15">测距：15s 稳态</option>
      <option value="steady10">测距：10s 稳态</option>
      <option value="steady5">测距：5s 稳态</option>
      <option value="fast">测距：0.5s 快拍</option>
    </select>
    <select id="modeSelP" title="感知采集模式">
      <option value="fast" selected>感知：0.5s 快拍</option>
      <option value="steady3">感知：3s 稳态</option>
      <option value="steady5">感知：5s 稳态</option>
      <option value="steady10">感知：10s 稳态</option>
    </select>
    <div class="seg-toggle" title="切换实时深度预览或仅采集时刷新">
      <button id="btnDepthLive" class="on" type="button">实时深度</button>
      <button id="btnDepthCap" type="button">仅采集出图</button>
    </div>
    <button id="btnBlend" type="button" title="伪彩叠加灰度边缘">叠加原图</button>
    <button id="btnBackLive" type="button" title="中栏切回实时深度流">返回实时深度</button>
    <button id="btnUndo" type="button" title="撤销当前页最后一站">撤销上一站</button>
    <button id="btnCancelR" class="danger hidden" type="button">取消测距</button>
    <select id="usafSel" title="USAF 条纹档位">
      <option value="auto" selected>USAF 自动</option>
      <option value="-6-5">USAF -6-5</option>
      <option value="-6-4">USAF -6-4</option>
      <option value="-6-3">USAF -6-3</option>
      <option value="-6-2">USAF -6-2</option>
    </select>
    <button id="btnClearHint" class="hidden" type="button">清除靶心</button>
    <span id="hintTip" class="eng-hint hidden">展开抽屉时点击左图设靶心</span>
  </div>
  <div class="eng-row">
    <input id="remoteUrl" type="text" style="width:230px" placeholder="远端机位 URL (如 /mtx/target/whep)">
    <button id="btnRemoteToggle" type="button">显示远端机位</button>
    <button id="btnRemoteFit" type="button" title="切换远端画面铺满裁切或完整显示">实景：铺满</button>
    <a id="btnCsvR" class="btn" href="/ranging/measurements.csv" download>测距 CSV</a>
    <a id="btnCsvP" class="btn" href="/perception/table10_measurements.csv" download>感知 CSV</a>
    <button id="btnQuit" class="danger" type="button">退出服务</button>
    <span id="errDrawer" class="err-inline"></span>
  </div>
</section>

<section id="anchorBar" class="anchor-bar hidden">
  <div class="anchor-l"><span id="anchorTitle">零点未锚定</span></div>
  <div class="anchor-r"><span id="anchorDots" class="dots hidden"></span><span id="anchorDetail"></span></div>
</section>

<section class="views" id="viewsGrid">
  <div class="card">
    <div class="frame" id="liveFrame">
      <img id="live" src="/stream/live.mjpg" alt="">
      <div id="hintDot" class="hint-dot hidden"></div>
      <div class="vbadge"><span id="liveDot" class="vdot"></span><span id="liveLabel">光场实时画面</span></div>
      <div class="focus-hint">点击放大 [1]</div>
    </div>
  </div>
  <div class="card">
    <div class="frame" id="rightFrame">
      <img id="depthLive" src="/stream/depth.mjpg" alt="">
      <img id="shotImg" class="hidden" alt="">
      <div class="vbadge"><span id="rightDot" class="vdot"></span><span id="rightLabel">全幅深度伪彩图</span></div>
      <div class="focus-hint">点击放大 [2]</div>
    </div>
  </div>
  <div class="card hidden" id="remoteCard">
    <div class="frame" id="remoteFrame">
      <img id="remoteImg" class="hidden cover" alt="">
      <video id="remoteVideo" class="hidden cover" autoplay muted playsinline></video>
      <iframe id="remoteIframe" class="hidden" allow="autoplay; fullscreen"></iframe>
      <div id="remoteMsg" class="remote-msg hidden"></div>
      <div class="vbadge"><span id="remoteDot" class="vdot"></span><span id="remoteLabel">现场靶标实景</span></div>
      <div class="focus-hint">点击放大 [3]</div>
    </div>
  </div>
</section>

<!-- ==================== TAB 1: DEPTH RANGING (Indicator 1.4, Table 2-10) ==================== -->
<div id="paneRanging">
  <section class="hero-row">
    <button id="btnShotR" class="hero-btn r" type="button" disabled>
      <div id="btnProgR" class="hero-prog"></div>
      <span id="btnLblR" class="hero-lbl">开始测距</span>
    </button>
    <div class="metric">
      <div class="mlabel"><span>光场测距</span><span class="mtag blue">目标深度</span></div>
      <div class="mval-wrap"><span id="vLf" class="mval">—</span><span class="munit">m</span></div>
    </div>
    <div class="metric">
      <div class="mlabel"><span>参考深度</span><span id="tagRefR" class="mtag">激光雷达</span></div>
      <div class="mval-wrap"><span id="vRefR" class="mval">—</span><span class="munit">m</span></div>
    </div>
    <div class="metric">
      <div class="mlabel"><span>绝对误差</span><span class="mtag ok">平均 &lt; 1.0 m</span></div>
      <div class="mval-wrap"><span id="vErr" class="mval">—</span><span class="munit">m</span></div>
    </div>
  </section>

  <section id="sumBarR" class="summary hidden">
    <div id="sumTitleR">累计有效测距 0 站</div>
    <div class="sum-items">
      <div class="sum-item">平均误差<span id="sumMae">—</span></div>
      <div class="sum-item">最大误差<span id="sumMax" class="neutral">—</span></div>
      <div class="sum-item">判定<span id="sumJudgeR">—</span></div>
    </div>
  </section>

  <section class="bottom">
    <div class="plotbox"><svg id="plotR" viewBox="0 0 640 212"></svg></div>
    <div class="tablebox">
      <table>
        <thead><tr><th>序号</th><th>参考深度</th><th>光场测距</th><th class="num">绝对误差</th></tr></thead>
        <tbody id="tbodyR"></tbody>
      </table>
    </div>
  </section>
</div>

<!-- ==================== TAB 2: PERCEPTION RANGE (Indicator 1.3, Table 2-9) ==================== -->
<div id="panePerception" class="hidden">
  <section class="hero-row">
    <button id="btnShotP" class="hero-btn p" type="button" disabled>
      <div id="btnProgP" class="hero-prog"></div>
      <span id="btnLblP" class="hero-lbl">开始测量</span>
    </button>
    <div class="metric">
      <div class="mlabel"><span>参考深度</span><span id="tagRefP" class="mtag">激光雷达</span></div>
      <div class="mval-wrap"><span id="vRefP" class="mval">—</span><span class="munit">m</span></div>
    </div>
    <div class="metric">
      <div class="mlabel"><span>重构 MTF</span><span id="tagUsaf" class="mtag teal">USAF —</span></div>
      <div class="mval-wrap"><span id="vMtf" class="mval">—</span></div>
    </div>
    <div class="metric">
      <div class="mlabel"><span>有效感知范围</span><span class="mtag ok">指标 ≥ 10 m</span></div>
      <div class="mval-wrap"><span id="vRange" class="mval">—</span><span class="munit">m</span></div>
    </div>
  </section>

  <section id="sumBarP" class="summary hidden">
    <div id="sumTitleP">累计有效测站 0 站</div>
    <div class="sum-items">
      <div class="sum-item">达标区间<span id="sumSpan" class="teal">—</span></div>
      <div class="sum-item">峰值 MTF<span id="sumPeak" class="neutral">—</span></div>
      <div class="sum-item">判定<span id="sumJudge">—</span></div>
    </div>
  </section>

  <section class="bottom">
    <div class="plotbox"><svg id="plotP" viewBox="0 0 640 212"></svg></div>
    <div class="tablebox">
      <table>
        <thead><tr><th>序号</th><th>参考深度</th><th>USAF 编号</th><th>MTF</th><th class="num">状态</th></tr></thead>
        <tbody id="tbodyP"></tbody>
      </table>
    </div>
  </section>
</div>
</main>

<!-- ==================== CLICK-TO-FOCUS LIGHTBOX (Keys 1/2/3 or Click Panel) ==================== -->
<div id="focusModal" class="focus-modal hidden" role="dialog" aria-modal="true">
  <div class="focus-box">
    <div class="focus-head">
      <div class="focus-head-l"><span class="vdot"></span><span id="focusTitle">画面特写</span></div>
      <button id="btnCloseFocus" class="focus-close" type="button">恢复三屏 [Esc]</button>
    </div>
    <div class="focus-stage">
      <img id="focusImg" class="hidden" alt="">
      <video id="focusVideo" class="hidden" autoplay muted playsinline></video>
      <iframe id="focusIframe" class="hidden" allow="autoplay; fullscreen"></iframe>
    </div>
  </div>
</div>

<script>
const $=id=>document.getElementById(id);
let st=null, activeTab='ranging', ended=false, busyCli=false, pollLock=false;
let selIdR=null, selIdP=null, rShowFrozen=false;
let lastShotSrc='', lastRemoteSrc='', modeInitR=false, modeInitP=false, engOpen=false;
let mtxReader=null, mtxScriptPromise=null, remoteCover=true;
let focusPanel=0;
let errR='', errP='';

const fmt2=v=>Number.isFinite(v)?v.toFixed(2):'—';
const fmt3=v=>Number.isFinite(v)?v.toFixed(3):'—';
const sfmt2=v=>Number.isFinite(v)?((v>=0?'+':'')+v.toFixed(2)):'—';

function tickClock(){
  const d=new Date(), p=n=>String(n).padStart(2,'0');
  $('clock').textContent=`${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
}
tickClock(); setInterval(tickClock, 500);

async function post(url, body, timeoutMs){
  const ms=Number.isFinite(timeoutMs)?timeoutMs:(url.includes('/capture')?120000:25000);
  const ctrl=typeof AbortController==='function'?new AbortController():null;
  const tid=ctrl?setTimeout(()=>ctrl.abort(), ms):null;
  try{
    const opts={method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})};
    if(ctrl) opts.signal=ctrl.signal;
    const r=await fetch(url, opts);
    return await r.json();
  }finally{if(tid!==null) clearTimeout(tid);}
}

function setTab(tab){
  if(busyCli || (st && st.busy)) return;
  activeTab=tab;
  $('tabRanging').className='tab'+(tab==='ranging'?' active-r':'');
  $('tabPerception').className='tab'+(tab==='perception'?' active-p':'');
  $('paneRanging').classList.toggle('hidden', tab!=='ranging');
  $('panePerception').classList.toggle('hidden', tab!=='perception');
  lastShotSrc='';
  post('/api/active_tab', {tab}).catch(()=>{});
  render();
  if(focusPanel>0) syncFocusModal();
}

function imageRect(){
  const img=$('live'), box=img.getBoundingClientRect();
  if(!img.naturalWidth || !box.width || !box.height) return null;
  const scale=Math.min(box.width/img.naturalWidth, box.height/img.naturalHeight);
  const width=img.naturalWidth*scale, height=img.naturalHeight*scale;
  return {left:box.left+(box.width-width)/2, top:box.top+(box.height-height)/2, width, height};
}

function drawHint(){
  const hd=$('hintDot');
  if(activeTab!=='perception' || !st?.perception){ hd.classList.add('hidden'); return; }
  const hint=st.perception.click_hint_xy, box=imageRect(), outer=$('liveFrame').getBoundingClientRect();
  hd.classList.toggle('hidden', !hint||!box);
  $('btnClearHint').classList.toggle('hidden', !hint);
  if(!hint || !box) return;
  hd.style.left=`${box.left-outer.left+(hint[0]+0.5)/st.perception.lat_wh[0]*box.width}px`;
  hd.style.top=`${box.top-outer.top+(hint[1]+0.5)/st.perception.lat_wh[1]*box.height}px`;
}

function drawPlotR(recs){
  const svg=$('plotR');
  const pts=recs.filter(r=>Number.isFinite(r.z_ref_m)&&Number.isFinite(r.error_m));
  const W=640,H=212,L=54,R=22,T=20,B=34, pw=W-L-R, ph=H-T-B;
  let xmin=94, xmax=107;
  if(pts.length){
    const xs=pts.map(p=>p.z_ref_m);
    xmin=Math.min(...xs)-1.5; xmax=Math.max(...xs)+1.5;
    if(xmax-xmin<6){const m=0.5*(xmin+xmax);xmin=m-3;xmax=m+3;}
  }
  const ymax=Math.max(1.4, ...pts.map(p=>Math.abs(p.error_m)*1.28));
  const sx=x=>L+(x-xmin)/(xmax-xmin)*pw;
  const sy=y=>T+(ymax-y)/(2*ymax)*ph;
  const yP=sy(1.0), yM=sy(-1.0), y0=sy(0);
  let out=`<rect x="${L}" y="${yP.toFixed(1)}" width="${pw}" height="${(yM-yP).toFixed(1)}" fill="#dcfce7" opacity="0.72"/>`;
  out+=`<line x1="${L}" y1="${y0.toFixed(1)}" x2="${W-R}" y2="${y0.toFixed(1)}" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="5,4"/>`;
  out+=`<line x1="${L}" y1="${T}" x2="${L}" y2="${H-B}" stroke="#94a3b8" stroke-width="1.5"/>`;
  out+=`<line x1="${L}" y1="${H-B}" x2="${W-R}" y2="${H-B}" stroke="#94a3b8" stroke-width="1.5"/>`;
  for(const yv of [-1,0,1]){
    const py=sy(yv);
    out+=`<text x="${L-8}" y="${(py+5).toFixed(1)}" text-anchor="end" font-size="13" font-weight="600" fill="#475569">${yv>0?'+1':yv}</text>`;
  }
  out+=`<text x="${L}" y="${H-10}" font-size="13" font-weight="600" fill="#475569">${xmin.toFixed(0)} m</text>`;
  out+=`<text x="${W-R}" y="${H-10}" text-anchor="end" font-size="13" font-weight="600" fill="#475569">${xmax.toFixed(0)} m</text>`;
  if(pts.length>1){
    const sorted=[...pts].sort((a,b)=>a.z_ref_m-b.z_ref_m);
    const poly=sorted.map(p=>`${sx(p.z_ref_m).toFixed(1)},${sy(p.error_m).toFixed(1)}`).join(' ');
    out+=`<polyline points="${poly}" fill="none" stroke="#2563eb" stroke-width="2" opacity="0.42"/>`;
  }
  for(const p of pts){
    const cx=sx(p.z_ref_m), cy=sy(p.error_m);
    const col=Math.abs(p.error_m)<1.0?'#15803d':'#64748b';
    const rad=p.id===selIdR?8:6;
    out+=`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${rad}" fill="${col}" stroke="#fff" stroke-width="2.2"/>`;
  }
  svg.innerHTML=out;
}

function drawPlotP(recs, sm){
  const svg=$('plotP');
  const pts=recs.filter(r=>Number.isFinite(r.z_ref_m)&&Number.isFinite(r.mtf)).sort((a,b)=>a.z_ref_m-b.z_ref_m);
  const W=640,H=212,L=50,R=22,T=20,B=34, pw=W-L-R, ph=H-T-B;
  let xmin=89, xmax=111;
  if(pts.length){xmin=Math.min(89, pts[0].z_ref_m-1.5); xmax=Math.max(111, pts[pts.length-1].z_ref_m+1.5);}
  const ymax=Math.max(0.65, ...pts.map(p=>p.mtf*1.15));
  const sx=x=>L+(x-xmin)/(xmax-xmin)*pw;
  const sy=y=>T+(ymax-y)/ymax*ph;
  const y02=sy(0.2);
  let out='';
  if(sm && Number.isFinite(sm.z_min_pass_m) && Number.isFinite(sm.z_max_pass_m) && sm.z_max_pass_m>sm.z_min_pass_m){
    const xA=sx(sm.z_min_pass_m), xB=sx(sm.z_max_pass_m);
    out+=`<rect x="${xA.toFixed(1)}" y="${T}" width="${(xB-xA).toFixed(1)}" height="${(y02-T).toFixed(1)}" fill="#dcfce7" opacity="0.72"/>`;
  }
  out+=`<line x1="${L}" y1="${y02.toFixed(1)}" x2="${W-R}" y2="${y02.toFixed(1)}" stroke="#15803d" stroke-width="2" stroke-dasharray="6,4"/>`;
  out+=`<text x="${L+6}" y="${(y02+15).toFixed(1)}" font-size="13" font-weight="700" fill="#15803d">MTF = 0.2 阈值</text>`;
  out+=`<line x1="${L}" y1="${T}" x2="${L}" y2="${H-B}" stroke="#94a3b8" stroke-width="1.5"/>`;
  out+=`<line x1="${L}" y1="${H-B}" x2="${W-R}" y2="${H-B}" stroke="#94a3b8" stroke-width="1.5"/>`;
  for(const yv of [0.0,0.2,0.4,0.6]){
    if(yv<=ymax+1e-6) out+=`<text x="${L-8}" y="${(sy(yv)+5).toFixed(1)}" text-anchor="end" font-size="13" font-weight="600" fill="#475569">${yv.toFixed(1)}</text>`;
  }
  for(let zv=Math.ceil(xmin/5)*5; zv<=xmax; zv+=5){
    out+=`<text x="${sx(zv).toFixed(1)}" y="${H-10}" text-anchor="middle" font-size="13" font-weight="600" fill="#475569">${zv} m</text>`;
  }
  let d='', prev=null;
  for(const [z,m] of sm.curve_points||[]){
    if(m===null){prev=null;continue;}
    d+=`${prev!==null&&z-prev<=sm.max_gap_m?'L':'M'}${sx(z).toFixed(1)},${sy(m).toFixed(1)} `;
    prev=z;
  }
  out+=`<path d="${d}" fill="none" stroke="#0d9488" stroke-width="2.6"/>`;
  for(const p of pts){
    const cx=sx(p.z_ref_m), cy=sy(p.mtf);
    const col=(p.valid_for_range===false || p.mtf<=0.2)?'#94a3b8':'#15803d';
    const rad=p.id===selIdP?8:5.5;
    out+=`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${rad}" fill="${col}" stroke="#fff" stroke-width="2"/>`;
  }
  svg.innerHTML=out;
}

function updateRightCanvas(curR, curP, dSt){
  const dl=$('depthLive'), si=$('shotImg'), rb=$('rightLabel'), rd=$('rightDot');
  if(activeTab==='ranging'){
    const isLiveMode=(dSt.mode==='live');
    // Badge stays fixed green dot + '全幅深度伪彩图' (no FPS, no station #N, no dot toggle)
    rb.textContent='全幅深度伪彩图';
    rd.className='vdot';
    if(isLiveMode && !rShowFrozen){
      dl.classList.remove('hidden'); si.classList.add('hidden');
    }else if(curR){
      dl.classList.add('hidden'); si.classList.remove('hidden');
      const want=`/ranging/depth_shot/${curR.id}.jpg`;
      if(lastShotSrc!==want){ si.src=`${want}?t=${Date.now()}`; lastShotSrc=want; }
    }else{
      dl.classList.toggle('hidden', !isLiveMode); si.classList.add('hidden');
    }
  }else{
    dl.classList.add('hidden');
    rb.textContent='百米重构与 MTF 波形';
    rd.className='vdot';
    if(curP){
      si.classList.remove('hidden');
      const want=`/perception/shot/${curP.id}.jpg`;
      if(lastShotSrc!==want){ si.src=`${want}?t=${Date.now()}`; lastShotSrc=want; }
    }else{
      si.classList.add('hidden');
    }
  }
}

function normalizeWhepUrl(raw){
  const u=String(raw||'').trim();
  if(!u) return '';
  if(u.startsWith('/mtx/')){
    if(u.endsWith('/whep')) return u;
    return u.replace(/\/+$/,'')+'/whep';
  }
  const mMtx=u.match(/^(?:mtx|whep):\/\/(?:[^/]+\/)?([^/?#]+)/i);
  if(mMtx) return `/mtx/${mMtx[1]}/whep`;
  const m8889=u.match(/^https?:\/\/(?:127\.0\.0\.1|localhost|100\.\d+\.\d+\.\d+|[^/:]+):8889\/([^/?#]+)/i);
  if(m8889) return `/mtx/${m8889[1]}/whep`;
  if(/\/whep(?:\?|$)/i.test(u)) return u;
  return '';
}

function loadMtxReaderScript(){
  if(window.MediaMTXWebRTCReader) return Promise.resolve();
  if(!mtxScriptPromise){
    mtxScriptPromise=new Promise((resolve, reject)=>{
      const sc=document.createElement('script');
      sc.src='/mtx/target/reader.js';
      sc.onload=()=>resolve();
      sc.onerror=()=>reject(new Error('stream_init_failed'));
      document.head.appendChild(sc);
    });
  }
  return mtxScriptPromise;
}

function stopMtxReader(){
  if(mtxReader){
    try{ mtxReader.close(); }catch(_){}
    mtxReader=null;
  }
  const rv=$('remoteVideo');
  if(rv && rv.srcObject){ rv.srcObject=null; }
  const fv=$('focusVideo');
  if(fv && fv.srcObject){ fv.srcObject=null; }
}

function startMtxReader(whepUrl){
  stopMtxReader();
  const rv=$('remoteVideo'), rm=$('remoteMsg'), rd=$('remoteDot'), rl=$('remoteLabel');
  rm.textContent='现场实景连接中'; rm.classList.remove('hidden');
  rd.className='vdot idle'; rl.textContent='现场靶标实景';
  loadMtxReaderScript().then(()=>{
    if(lastRemoteSrc!==('whep:'+whepUrl)) return;
    const absUrl=new URL(whepUrl, window.location.origin).href;
    mtxReader=new window.MediaMTXWebRTCReader({
      url: absUrl,
      onError: ()=>{
        rm.textContent='现场实景连接中';
        rm.classList.remove('hidden');
        rd.className='vdot idle';
        rl.textContent='现场靶标实景';
      },
      onTrack: (evt)=>{
        rm.classList.add('hidden');
        rd.className='vdot';
        rl.textContent='现场靶标实景';
        rv.srcObject=evt.streams[0];
        rv.play().catch(()=>{});
        if(focusPanel===3) syncFocusModal();
      },
    });
  }).catch(()=>{
    rm.textContent='现场实景连接中';
    rm.classList.remove('hidden');
    rd.className='vdot idle';
  });
}

function updateRemoteCard(rem){
  const en=!!(rem && rem.enabled && rem.url);
  const url=(rem && rem.url)||'';
  $('viewsGrid').classList.toggle('with-remote', en);
  $('remoteCard').classList.toggle('hidden', !en);
  $('btnRemoteToggle').textContent=en?'隐藏远端机位':'显示远端机位';
  $('btnRemoteFit').textContent=remoteCover?'实景：铺满':'实景：完整';
  $('remoteVideo').classList.toggle('cover', remoteCover);
  $('remoteImg').classList.toggle('cover', remoteCover);
  if(document.activeElement!==$('remoteUrl') && url && !$('remoteUrl').value){
    $('remoteUrl').value=url;
  }
  const rImg=$('remoteImg'), rVid=$('remoteVideo'), rIf=$('remoteIframe'), rMsg=$('remoteMsg');
  if(!en){
    stopMtxReader();
    if(lastRemoteSrc){ rImg.removeAttribute('src'); rIf.removeAttribute('src'); lastRemoteSrc=''; }
    rImg.classList.add('hidden'); rVid.classList.add('hidden'); rIf.classList.add('hidden');
    rMsg.classList.add('hidden');
    if(focusPanel===3) closeFocus();
    return;
  }
  $('remoteLabel').textContent='现场靶标实景';
  const whepUrl=normalizeWhepUrl(url);
  if(whepUrl){
    rImg.classList.add('hidden'); rIf.classList.add('hidden'); rVid.classList.remove('hidden');
    rImg.removeAttribute('src'); rIf.removeAttribute('src');
    const key='whep:'+whepUrl;
    if(lastRemoteSrc!==key){ lastRemoteSrc=key; startMtxReader(whepUrl); }
    return;
  }
  stopMtxReader();
  rVid.classList.add('hidden'); rMsg.classList.add('hidden');
  const isIframe=/vdo\.ninja|^https:\/\//i.test(url) && !/(\.mjpg|\.mjpeg|\/video(\?|$)|\/mjpeg)/i.test(url);
  if(isIframe){
    rImg.classList.add('hidden'); rIf.classList.remove('hidden');
    $('remoteDot').className='vdot';
    if(lastRemoteSrc!==url){ rIf.src=url; lastRemoteSrc=url; }
  }else{
    rIf.classList.add('hidden'); rImg.classList.remove('hidden');
    $('remoteDot').className='vdot'+(rem.connected?'':' idle');
    const proxy='/stream/remote.mjpg';
    if(lastRemoteSrc!==proxy){ rImg.src=proxy; lastRemoteSrc=proxy; }
  }
}

function syncFocusModal(){
  const fi=$('focusImg'), fv=$('focusVideo'), fif=$('focusIframe'), ft=$('focusTitle');
  if(focusPanel===0){
    $('focusModal').classList.add('hidden');
    if(fv.srcObject) fv.srcObject=null;
    fi.removeAttribute('src');
    if(fif.getAttribute('src')) fif.removeAttribute('src');
    fi.classList.add('hidden'); fv.classList.add('hidden'); fif.classList.add('hidden');
    return;
  }
  $('focusModal').classList.remove('hidden');
  if(focusPanel===1){
    ft.textContent='光场实时画面（特写）';
    fv.classList.add('hidden'); if(fv.srcObject) fv.srcObject=null;
    fif.classList.add('hidden'); if(fif.getAttribute('src')) fif.removeAttribute('src');
    fi.classList.remove('hidden');
    if(fi.getAttribute('src')!=='/stream/live.mjpg') fi.src='/stream/live.mjpg';
  }else if(focusPanel===2){
    ft.textContent=activeTab==='ranging'?'全幅深度伪彩图（特写）':'百米重构与 MTF 波形（特写）';
    fv.classList.add('hidden'); if(fv.srcObject) fv.srcObject=null;
    fif.classList.add('hidden'); if(fif.getAttribute('src')) fif.removeAttribute('src');
    fi.classList.remove('hidden');
    const srcEl=!$('shotImg').classList.contains('hidden') ? $('shotImg') : $('depthLive');
    const want=srcEl.getAttribute('src')||'/stream/depth.mjpg';
    if(fi.getAttribute('src')!==want) fi.src=want;
  }else if(focusPanel===3){
    ft.textContent='现场靶标实景（特写）';
    const rv=$('remoteVideo'), rIf=$('remoteIframe');
    if(!rv.classList.contains('hidden')){
      fi.classList.add('hidden'); fi.removeAttribute('src');
      fif.classList.add('hidden'); if(fif.getAttribute('src')) fif.removeAttribute('src');
      fv.classList.remove('hidden');
      if(rv.srcObject){
        if(fv.srcObject!==rv.srcObject){ fv.srcObject=rv.srcObject; fv.play().catch(()=>{}); }
      }else if(fv.srcObject){
        fv.srcObject=null;
      }
    }else if(!rIf.classList.contains('hidden') && rIf.getAttribute('src')){
      fi.classList.add('hidden'); fi.removeAttribute('src');
      fv.classList.add('hidden'); if(fv.srcObject) fv.srcObject=null;
      fif.classList.remove('hidden');
      const want=rIf.getAttribute('src');
      if(fif.getAttribute('src')!==want) fif.src=want;
    }else{
      fv.classList.add('hidden'); if(fv.srcObject) fv.srcObject=null;
      fif.classList.add('hidden'); if(fif.getAttribute('src')) fif.removeAttribute('src');
      const want=$('remoteImg').getAttribute('src')||'';
      if(want){
        fi.classList.remove('hidden');
        if(fi.getAttribute('src')!==want) fi.src=want;
      }else{
        fi.classList.add('hidden'); fi.removeAttribute('src');
      }
    }
  }
}

function openFocus(panelIdx){
  if(panelIdx===3 && $('remoteCard').classList.contains('hidden')) return;
  focusPanel=panelIdx;
  syncFocusModal();
}
function closeFocus(){
  focusPanel=0;
  syncFocusModal();
}

function render(){
  if(!st) return;
  const rSt=st.ranging||{}, pSt=st.perception||{}, dSt=st.depth||{}, cam=st.cam||{};
  const recsR=(rSt.records||[]).concat(rSt.pending_records||[]);
  const recsP=pSt.records||[];
  const aj=rSt.anchor_job||{state:'idle'};
  const ancRun=(aj.state==='running')||!!rSt.anchor_session_active;
  const busy=st.busy||busyCli||ancRun;

  if(!selIdR && recsR.length) selIdR=recsR[recsR.length-1].id;
  if(!selIdP && recsP.length) selIdP=recsP[recsP.length-1].id;
  const curR=recsR.find(r=>r.id===selIdR)||(recsR.length?recsR[recsR.length-1]:null);
  const curP=recsP.find(r=>r.id===selIdP)||(recsP.length?recsP[recsP.length-1]:null);

  // Minimalist header status pill (zero /15 denominators, zero skip/sat/search internal jargon)
  const pill=$('pill'), pillTxt=$('pillTxt');
  const curCapTot=(activeTab==='ranging'?rSt.cap_tot:pSt.cap_tot)||0;
  const curCapCur=(activeTab==='ranging'?rSt.cap_cur:pSt.cap_cur)||0;
  const curCapState=(activeTab==='ranging'?(rSt.cap_state||''):'');
  let ptxt='就绪', pcls='pill ok';
  if(ended){ptxt='已退出';pcls='pill';}
  else if(curCapState==='saturated'){ptxt='靶面过曝·请降曝光';pcls='pill warn';}
  else if(ancRun){
    if(curCapState==='waiting_clear'){ptxt='锚定·等待清场';pcls='pill warn';}
    else if(curCapState==='waiting_target'){ptxt='锚定·未检出靶标';pcls='pill warn';}
    else{ptxt='锚定中';pcls='pill busy';}
  }
  else if(busy){
    if(curCapState==='waiting_clear'){ptxt='等待画面稳定';pcls='pill warn';}
    else if(curCapState==='waiting_target'){ptxt='未检出靶标';pcls='pill warn';}
    else{ptxt=activeTab==='ranging'?'测距中':'测量中';pcls='pill busy';}
  }
  else if(!cam.fresh){ptxt='连接中';pcls='pill warn';}
  pillTxt.textContent=ptxt; pill.className=pcls;

  $('liveDot').className='vdot'+(cam.fresh?'':' idle');
  $('liveFrame').classList.toggle('click-hint', activeTab==='perception' && engOpen);
  $('liveLabel').textContent='光场实时画面';

  // Engineering drawer visibility & internal telemetry
  $('btnEng').classList.toggle('open', engOpen);
  $('engDrawer').classList.toggle('hidden', !engOpen);
  $('hintTip').classList.toggle('hidden', activeTab!=='perception');

  const tp=$('tempPill');
  if(Number.isFinite(cam.sensor_temp_c)){
    tp.textContent=`传感器 ${cam.sensor_temp_c.toFixed(1)} °C`;
    tp.classList.remove('hidden');
  }else{ tp.classList.add('hidden'); }

  $('depthFpsPill').textContent=(dSt.fps>0)?`深度预览 ${dSt.fps.toFixed(1)} FPS`:'深度预览 —';
  $('btnGuideBox').textContent=st.show_guide_box?'瞄准框：开':'瞄准框：关';
  $('expSel').disabled=ended||busy||!cam.fresh;
  if(!cam.exp_pending && document.activeElement!==$('expSel')){
    const ev=String(Math.round(cam.exp_ms||30));
    if([...$('expSel').options].some(o=>o.value===ev)) $('expSel').value=ev;
  }

  const ll=st?.lidar?.live_target||null;
  const llp=$('liveLidarPill');
  if(ll && ll.ok && Number.isFinite(ll.z_m) && (ll.age_s===null || ll.age_s<5.0)){
    if(ll.ambiguous){ llp.textContent=`实时雷达 ${ll.z_m.toFixed(2)} m (多目标)`; llp.className='pill warn'; }
    else if(ll.occluded){ llp.textContent=`实时雷达 ${ll.z_m.toFixed(2)} m (遮挡)`; llp.className='pill warn'; }
    else{ llp.textContent=`实时雷达 ${ll.z_m.toFixed(2)} m`; llp.className='pill ok'; }
  }else{
    llp.textContent='实时雷达 —'; llp.className='pill';
  }

  $('btnWhite').disabled=ended||busy||!cam.fresh||!!rSt.has_white;
  $('btnWhite').textContent=rSt.has_white?'白场 ✓':'拍白场';
  $('btnWhite').title=rSt.has_white?'已加载配对白场（锁定防误触）':'镜头前放置白板后拍摄白场';

  const btnA=$('btnAnchor');
  const za=rSt.calib_zero_anchor||null;
  const cp=$('calibPill');
  const MODEL_LBL={pwlin_invz:'三段线性',linear_invz:'线性',quad_invz:'二次'};
  if(rSt.has_calib){
    const ml=MODEL_LBL[rSt.calib_model_type]||rSt.calib_model_type||'标定';
    const zr=(Array.isArray(rSt.calib_z_range_m)&&rSt.calib_z_range_m.length===2&&Number.isFinite(rSt.calib_z_range_m[0])&&Number.isFinite(rSt.calib_z_range_m[1]))
      ? ` ${Math.round(rSt.calib_z_range_m[0])}–${Math.round(rSt.calib_z_range_m[1])}m` : '';
    const zaTag=(za && Number.isFinite(za.z_anchor_mean_m))
      ? (rSt.calib_anchor_drift_warn?' · 锚定待复核':` · 锚定 ${za.z_anchor_mean_m.toFixed(1)}m`)
      : ' · 未锚定';
    cp.textContent=`${ml}${zr}${zaTag}`;
    cp.className='pill '+(rSt.calib_anchor_drift_warn?'warn':(za?'ok':''));
    cp.classList.remove('hidden');
  }else{ cp.classList.add('hidden'); }

  if(aj.state==='running'){
    btnA.textContent='取消锚定'; btnA.className='danger'; btnA.disabled=ended||aj.phase==='reloading';
    btnA.title=aj.phase==='reloading'?'已进入热载提交阶段，等待完成':'中止当前零点锚定';
  }else{
    btnA.textContent=za?'重新锚定':'零点锚定'; btnA.className='accent';
    btnA.disabled=ended||busy||!cam.fresh||!rSt.can_anchor||(rSt.records||[]).length>0||!rSt.has_white;
    btnA.title='自适应微块锚定（每块 18 帧 ≈ 7.7 s，SE ≤ 0.65 mpx 自动收敛，上限 240 s）';
  }
  $('btnQuit').disabled=ended||busy;

  // Anchor status banner
  const abar=$('anchorBar'), adots=$('anchorDots');
  if(aj.state==='running'){
    abar.className=(curCapState==='saturated')?'anchor-bar bad':'anchor-bar run';
    const tot=Number(aj.shot_tot)||4, cs=Number(aj.adaptive?(aj.n_valid||aj.shot_cur):aj.shot_cur)||0;
    const tse=Number.isFinite(aj.target_se_mpx)?aj.target_se_mpx.toFixed(2):'0.65';
    const baseMsg=aj.message||(aj.adaptive && cs>=tot?`零点锚定中 · 已攒 ${cs} 组（目标 SE ≤ ${tse} mpx）`:`零点锚定中 · 已攒 ${cs}/${tot} 组`);
    $('anchorTitle').textContent=(curCapState==='saturated')
      ? `靶面过曝（当前 ${Math.round(cam.exp_ms||30)} ms），请取消锚定并在右上角 ⚙ 调低曝光`
      : baseMsg;
    const nDots=Math.min(12, Math.max(tot, cs));
    let dHtml='';
    for(let k=0;k<nDots;k++){
      const cls=k<cs?'dot done':(k===cs?'dot cur':'dot');
      dHtml+=`<span class="${cls}"></span>`;
    }
    adots.innerHTML=dHtml; adots.classList.remove('hidden');
    const seVals=Object.values(aj.se_mpx||{}).filter(v=>Number.isFinite(v));
    const cntFallback=(aj.adaptive && cs>=tot)?`已攒 ${cs} 组`:`${cs}/${tot} 组`;
    const seStr=seVals.length?`SE ${Math.max(...seVals).toFixed(2)}/${tse} mpx`:cntFallback;
    const sk=Number(aj.skipped_blocks)||0;
    $('anchorDetail').textContent=sk>0?`${seStr} · 跳过 ${sk}`:seStr;
  }else if(aj.state==='failed'){
    abar.className='anchor-bar bad';
    adots.classList.add('hidden');
    $('anchorTitle').textContent=aj.message||'零点锚定未完成';
    $('anchorDetail').textContent=aj.error||'';
  }else if(aj.state==='ok' && engOpen){
    abar.className='anchor-bar ok';
    adots.classList.add('hidden');
    $('anchorTitle').textContent=za&&Number.isFinite(za.z_anchor_mean_m)?`零点已锚定（${za.z_anchor_mean_m.toFixed(2)} m）`:'零点已锚定';
    $('anchorDetail').textContent=aj.finished_at||'';
  }else{
    abar.className='anchor-bar hidden';
    adots.classList.add('hidden');
  }

  // Mode dropdown defaults
  if(!modeInitR && rSt.default_mode){
    if([...$('modeSelR').options].some(o=>o.value===rSt.default_mode)) $('modeSelR').value=rSt.default_mode;
    modeInitR=true;
  }
  if(!modeInitP && pSt.default_mode){
    if([...$('modeSelP').options].some(o=>o.value===pSt.default_mode)) $('modeSelP').value=pSt.default_mode;
    modeInitP=true;
  }

  // Drawer engineering buttons state
  const showCancelR=!ended && !ancRun && (rSt.busy || (busyCli && activeTab==='ranging'));
  $('btnCancelR').classList.toggle('hidden', !showCancelR);
  $('btnCancelR').disabled=!showCancelR;
  $('modeSelR').disabled=ended||busy;
  $('modeSelP').disabled=ended||busy;
  $('usafSel').disabled=ended||busy;
  const curLen=activeTab==='ranging'?(rSt.records||[]).length:recsP.length;
  $('btnUndo').disabled=ended||busy||curLen===0;
  $('btnDepthLive').className=dSt.mode==='live'?'on':'';
  $('btnDepthCap').className=dSt.mode==='on_capture'?'on':'';
  $('btnBlend').style.background=dSt.blend_gray?'#1e293b':'#fff';
  $('btnBlend').style.color=dSt.blend_gray?'#fff':'#1f2937';
  $('btnBackLive').disabled=!(dSt.mode==='live' && rShowFrozen);
  $('errDrawer').textContent=(activeTab==='ranging'?(errR||rSt.error):(errP||pSt.error))||'';

  // Tab 1 (Ranging) hero button + pure progress bar (no /15 denominator, no sub-caption)
  const rBusy=busy && (activeTab==='ranging');
  $('btnShotR').disabled=ended||busy||!cam.fresh;
  $('btnLblR').textContent=rBusy?'测距中…':'开始测距';
  const progR=$('btnProgR');
  if(rBusy){
    if(rSt.cap_tot>0 && rSt.cap_cur>0){
      progR.classList.remove('indet');
      progR.style.width=`${Math.min(100, Math.max(8, Math.round((rSt.cap_cur/rSt.cap_tot)*100)))}%`;
    }else{
      progR.classList.add('indet');
      progR.style.width='100%';
    }
  }else{
    progR.classList.remove('indet');
    progR.style.width='0%';
  }

  // Tab 1 KPI cards & Table 2-10 aligned summary + 4-column table
  $('vLf').textContent=curR?fmt2(curR.z_lf_m):'—';
  $('vRefR').textContent=curR?fmt2(curR.z_ref_m):'—';
  $('tagRefR').textContent=curR?.ref_source==='manual'?'手动参考':'激光雷达';
  const eEl=$('vErr');
  if(curR && Number.isFinite(curR.error_m)){
    const ae=Math.abs(curR.error_m);
    eEl.textContent=fmt2(ae);
    eEl.className='mval '+(ae<1.0?'good':'neutral');
  }else{ eEl.textContent='—'; eEl.className='mval'; }

  const smR=rSt.summary||{};
  if(smR.n>0 && Number.isFinite(smR.mae_m)){
    $('sumBarR').classList.remove('hidden');
    $('sumTitleR').textContent=`累计有效测距 ${smR.n} 站`;
    const maeOk=smR.mae_m<1.0;
    $('sumMae').textContent=`${fmt2(smR.mae_m)} m`;
    $('sumMae').className=maeOk?'good':'bad';
    $('sumMax').textContent=`${fmt2(smR.max_abs_m)} m`;
    $('sumMax').className='neutral';
    // Formal Indicator 1.4 pass criterion (Test Outline §3.4.4.2-5):
    // 5 contiguous valid shots at the SAME ~100 m target position (z in [95,105] m, within +-0.50 m of run[0],
    // same lateral x/y within +-0.30 m and circle cx/cy within +-12 px) under the SAME frozen calib_sha256 & exp_ms.
    // Always evaluates run.slice(0, 5) (first 5 shots of the run, never cherry-picking slice(-5)).
    const validXY=r=>{
      const xy=r.lidar&&r.lidar.board_xy_m;
      if(xy===undefined || xy===null) return {has:false, ok:true, v:null};
      const ok=Array.isArray(xy) && xy.length>=2 && Number.isFinite(xy[0]) && Number.isFinite(xy[1]);
      return {has:true, ok, v:ok?xy:null};
    };
    const validCirc=r=>{
      const c=r.circle;
      if(c===undefined || c===null) return {has:false, ok:true, v:null};
      const ok=typeof c==='object' && Number.isFinite(c.cx) && Number.isFinite(c.cy);
      return {has:true, ok, v:ok?c:null};
    };
    const samePosCfg=(a,b)=>{
      if((a.calib_sha256||'')!==(b.calib_sha256||'')) return false;
      if((a.exp_ms??null)!==(b.exp_ms??null)) return false;
      if((a.ref_source||'')!==(b.ref_source||'')) return false;
      if(Math.abs(a.z_ref_m-b.z_ref_m)>0.50) return false;
      if(a.ref_source!=='manual'){
        const xa=validXY(a), xb=validXY(b);
        if(!xa.ok || !xb.ok || xa.has!==xb.has) return false;
        if(xa.has && (Math.abs(xa.v[0]-xb.v[0])>0.30 || Math.abs(xa.v[1]-xb.v[1])>0.30)) return false;
      }
      const ca=validCirc(a), cb=validCirc(b);
      if(!ca.ok || !cb.ok || ca.has!==cb.has) return false;
      if(ca.has && (Math.abs(ca.v.cx-cb.v.cx)>12.0 || Math.abs(ca.v.cy-cb.v.cy)>12.0)) return false;
      return true;
    };
    const runs100=[];
    let curRun=[];
    for(const r of (rSt.records||[])){
      const lid=r.lidar||{};
      const isManualRef=(r.ref_source==='manual');
      const refOk=isManualRef || (r.lidar_ref_valid!==false && lid.ref_valid!==false && !lid.ambiguous);
      const xyOk=isManualRef || validXY(r).ok;
      const circOk=validCirc(r).ok;
      const isValid100=Number.isFinite(r.error_m) && Number.isFinite(r.z_ref_m)
        && r.z_ref_m>=95.0 && r.z_ref_m<=105.0
        && r.lf_ok!==false
        && refOk && !lid.occluded
        && xyOk && circOk
        && !r.occluded && !(Number(r.roi_sat_px)>0) && !(r.temporal && r.temporal.degraded_gate);
      if(!isValid100){
        if(curRun.length>=5) runs100.push(curRun);
        curRun=[];
        continue;
      }
      if(curRun.length===0 || samePosCfg(curRun[0], r)){
        curRun.push(r);
      }else{
        if(curRun.length>=5) runs100.push(curRun);
        curRun=[r];
      }
    }
    if(curRun.length>=5) runs100.push(curRun);
    const bestGroup=runs100.length?runs100[runs100.length-1].slice(0,5):null;
    if(bestGroup){
      const mae5=bestGroup.reduce((s,r)=>s+Math.abs(r.error_m),0)/bestGroup.length;
      const pass5=mae5<1.0;
      $('sumJudgeR').textContent=pass5?'达标（< 1.0 m）':'未达标';
      $('sumJudgeR').className=pass5?'good':'bad';
      $('sumJudgeR').title=`100m 同靶位同配置连续 5 次均值 ${mae5.toFixed(2)} m（${bestGroup.map(r=>r.id).join(', ')}）`;
    }else{
      $('sumJudgeR').textContent='继续采站';
      $('sumJudgeR').className='teal';
      $('sumJudgeR').title='需在约 100 m 同一靶位、同一标定配置下连续完成 5 次有效采集后正式判定';
    }
  }else{ $('sumBarR').classList.add('hidden'); }

  const tbR=$('tbodyR'); tbR.innerHTML='';
  for(let i=recsR.length-1;i>=0;i--){
    const r=recsR[i], tr=document.createElement('tr');
    if(r.id===selIdR) tr.className='sel';
    const hasErr=Number.isFinite(r.error_m);
    const ae=hasErr?Math.abs(r.error_m):NaN;
    const ec=hasErr?(ae<1.0?'good':'neutral'):'';
    tr.innerHTML=`<td>#${r.id.replace('pos_','')}</td><td>${fmt2(r.z_ref_m)} m</td><td>${fmt2(r.z_lf_m)} m</td><td class="num ${ec}">${hasErr?fmt2(ae)+' m':'—'}</td>`;
    tr.onclick=()=>{selIdR=r.id; rShowFrozen=true; lastShotSrc=''; render(); if(focusPanel===2) syncFocusModal();};
    tbR.appendChild(tr);
  }
  drawPlotR(recsR);

  // Tab 2 (Perception) hero button + KPI cards + Table 2-9 aligned summary + 5-column table
  const pBusy=busy && (activeTab==='perception');
  $('btnShotP').disabled=ended||busy||!cam.fresh||cam.exp_pending;
  $('btnLblP').textContent=pBusy?'测量中…':'开始测量';
  const progP=$('btnProgP');
  if(pBusy){
    if(pSt.cap_tot>0 && pSt.cap_cur>0){
      progP.classList.remove('indet');
      progP.style.width=`${Math.min(100, Math.max(12, Math.round((pSt.cap_cur/pSt.cap_tot)*100)))}%`;
    }else{
      progP.classList.add('indet');
      progP.style.width='100%';
    }
  }else{
    progP.classList.remove('indet');
    progP.style.width='0%';
  }

  const smP=pSt.summary||{};
  $('vRefP').textContent=curP?fmt2(curP.z_ref_m):'—';
  $('tagRefP').textContent=curP?.ref_source==='manual'?'手动参考':'激光雷达';
  $('tagUsaf').textContent=curP?`USAF ${curP.usaf_id||'—'}`:'USAF —';
  const mEl=$('vMtf');
  if(curP && Number.isFinite(curP.mtf)){
    mEl.textContent=fmt3(curP.mtf);
    mEl.className='mval '+(curP.valid_for_range===false?'muted':(curP.mtf>0.2?'good':'muted'));
  }else{ mEl.textContent='—'; mEl.className='mval'; }
  const rgEl=$('vRange');
  if(smP.n>0){
    rgEl.textContent=smP.range_m.toFixed(1);
    rgEl.className='mval '+(smP.passed_10m?'good':'teal');
  }else{ rgEl.textContent='—'; rgEl.className='mval'; }

  if(smP.n>0){
    $('sumBarP').classList.remove('hidden');
    $('sumTitleP').textContent=`累计有效测站 ${smP.n} 站（达标 ${smP.n_pass} 站）`;
    $('sumSpan').textContent=(Number.isFinite(smP.z_min_pass_m)&&Number.isFinite(smP.z_max_pass_m))?`${smP.z_min_pass_m.toFixed(1)}–${smP.z_max_pass_m.toFixed(1)} m`:'—';
    $('sumPeak').textContent=Number.isFinite(smP.mtf_max)?smP.mtf_max.toFixed(3):'—';
    $('sumJudge').textContent=smP.passed_10m?'达标（≥ 10 m）':'继续采站';
    $('sumJudge').className=smP.passed_10m?'good':'teal';
  }else{ $('sumBarP').classList.add('hidden'); }

  const tbP=$('tbodyP'); tbP.innerHTML='';
  for(let i=recsP.length-1;i>=0;i--){
    const r=recsP[i], tr=document.createElement('tr');
    if(r.id===selIdP) tr.className='sel';
    const isPass=Number.isFinite(r.mtf) && r.valid_for_range!==false && r.mtf>0.2;
    const isOut=Number.isFinite(r.mtf) && r.valid_for_range!==false && r.mtf<=0.2;
    const stCls=isPass?'good':'muted';
    const stTxt=isPass?'达标':(isOut?'边界外':(r.status_tag||'—'));
    tr.innerHTML=`<td>#${r.id.replace('pos_','')}</td><td>${fmt2(r.z_ref_m)} m</td><td>${r.usaf_id||'—'}</td><td class="${stCls}">${fmt3(r.mtf)}</td><td class="num ${stCls}">${stTxt}</td>`;
    tr.onclick=()=>{selIdP=r.id; lastShotSrc=''; render(); if(focusPanel===2) syncFocusModal();};
    tbP.appendChild(tr);
  }
  drawPlotP(recsP, smP);
  drawHint();
  updateRightCanvas(curR, curP, dSt);
  updateRemoteCard(st.remote_cam);
  if(focusPanel===2 || focusPanel===3) syncFocusModal();
}

async function poll(){
  if(pollLock||ended) return;
  pollLock=true;
  try{ const r=await fetch('/api/status'); if(r.ok){ st=await r.json(); render(); } }
  catch(_){} finally{ pollLock=false; }
}

$('tabRanging').onclick=()=>setTab('ranging');
$('tabPerception').onclick=()=>setTab('perception');
$('btnEng').onclick=()=>{ engOpen=!engOpen; render(); };
$('btnBackLive').onclick=()=>{ rShowFrozen=false; render(); if(focusPanel===2) syncFocusModal(); };
$('btnGuideBox').onclick=async()=>{
  const cur=!!(st?.show_guide_box);
  await post('/api/preview_config', {show_guide_box: !cur});
  await poll();
};

$('btnDepthLive').onclick=async()=>{ await post('/api/depth_config',{mode:'live'}); rShowFrozen=false; await poll(); };
$('btnDepthCap').onclick=async()=>{ await post('/api/depth_config',{mode:'on_capture'}); rShowFrozen=true; await poll(); };
$('btnBlend').onclick=async()=>{ const cur=!!(st?.depth?.blend_gray); await post('/api/depth_config',{blend_gray:!cur}); await poll(); };
$('btnRemoteToggle').onclick=async()=>{
  const curEn=!!(st?.remote_cam?.enabled);
  const url=$('remoteUrl').value.trim();
  if(!curEn && !url){ $('remoteUrl').focus(); return; }
  await post('/api/remote_cam',{url, enabled:!curEn});
  await poll();
};
$('btnRemoteFit').onclick=()=>{
  remoteCover=!remoteCover;
  render();
};
window.addEventListener('beforeunload', stopMtxReader);

$('btnShotR').onclick=async()=>{
  if($('btnShotR').disabled) return;
  errR=''; busyCli=true; render();
  try{
    const mv=$('manualRef').value.trim();
    const payload={mode:$('modeSelR').value||'smart_steady'};
    if(mv) payload.manual_ref_m=Number(mv);
    const res=await post('/api/ranging/capture', payload);
    if(res.ok && res.record){ selIdR=res.record.id; rShowFrozen=true; lastShotSrc=''; $('manualRef').value=''; }
    else if(!res.cancelled){ errR=res.error||'测距失败'; }
  }catch(e){ errR=String(e); }
  finally{ busyCli=false; render(); await poll(); }
};
$('btnCancelR').onclick=async()=>{
  try{
    const res=await post('/api/ranging/cancel_capture', {});
    if(res && !res.ok && res.error){ errR=res.error; render(); }
  }catch(e){ errR=String(e); render(); }
  await poll();
};
$('btnUndo').onclick=async()=>{
  if($('btnUndo').disabled) return;
  busyCli=true; render();
  try{
    if(activeTab==='ranging'){
      const res=await post('/api/ranging/undo',{});
      errR=res.ok?'':(res.error||'撤销失败');
      if(res.ok){ selIdR=null; lastShotSrc=''; }
    }else{
      const res=await post('/api/perception/undo',{});
      errP=res.ok?'':(res.error||'撤销失败');
      if(res.ok){ selIdP=null; lastShotSrc=''; }
    }
  }catch(e){ if(activeTab==='ranging') errR=String(e); else errP=String(e); }
  finally{ busyCli=false; render(); await poll(); }
};

$('btnShotP').onclick=async()=>{
  if($('btnShotP').disabled) return;
  errP=''; busyCli=true; render();
  try{
    const mv=$('manualRef').value.trim();
    const payload={mode:$('modeSelP').value, usaf_override:$('usafSel').value};
    if(mv) payload.manual_ref_m=Number(mv);
    const res=await post('/api/perception/capture', payload);
    if(res.ok && res.record){ selIdP=res.record.id; lastShotSrc=''; $('manualRef').value=''; }
    else errP=res.error||'采集失败';
  }catch(e){ errP=String(e); }
  finally{ busyCli=false; render(); await poll(); }
};

$('liveFrame').onclick=async(e)=>{
  if(activeTab==='perception' && engOpen){
    const rect=imageRect(); if(!rect) return;
    const xn=(e.clientX-rect.left)/rect.width, yn=(e.clientY-rect.top)/rect.height;
    if(xn<0||xn>1||yn<0||yn>1) return;
    await post('/api/perception/set_hint',{x_norm:xn,y_norm:yn});
    await poll();
    return;
  }
  openFocus(1);
};
$('rightFrame').onclick=()=>openFocus(2);
$('remoteFrame').onclick=()=>openFocus(3);
$('btnCloseFocus').onclick=closeFocus;
$('focusModal').onclick=(e)=>{ if(e.target===$('focusModal')) closeFocus(); };

$('liveFrame').oncontextmenu=async(e)=>{
  if(activeTab!=='perception') return;
  e.preventDefault();
  await post('/api/perception/set_hint',{x_norm:null,y_norm:null});
  await poll();
};
$('btnClearHint').onclick=async()=>{ await post('/api/perception/set_hint',{x_norm:null,y_norm:null}); await poll(); };
$('live').addEventListener('load', drawHint);
window.addEventListener('resize', drawHint);

$('expSel').onchange=async()=>{
  try{ await post('/api/exposure',{exp_ms:Number($('expSel').value)}); }catch(_){}
  await poll();
};
$('btnWhite').onclick=async()=>{
  if($('btnWhite').disabled) return;
  if(!window.confirm('确认镜头前已放置均匀白板，开始拍摄白场？')) return;
  busyCli=true; render();
  try{ await post('/api/capture_white',{}); }finally{ busyCli=false; await poll(); }
};
$('btnAnchor').onclick=async()=>{
  if($('btnAnchor').disabled) return;
  const aj=st?.ranging?.anchor_job||{};
  try{
    let res;
    if(aj.state==='running'){
      res=await post('/api/ranging/anchor_cancel',{});
    }else{
      const mv=$('manualRef').value.trim();
      const payload={adaptive:true, mode:'smart_steady', n_shots:4, max_se_mpx:0.65, max_blocks:16, max_wall_s:240, interval_s:1.0, reuse_recent:true};
      if(mv){
        const num=Number(mv);
        if(!Number.isFinite(num)){ errR='手输参考距离格式无效'; render(); return; }
        payload.manual_ref_m=num;
      }
      res=await post('/api/ranging/anchor_start', payload);
    }
    if(res && !res.ok && res.error){ errR=res.error; render(); }
    else{ errR=''; }
  }catch(e){ errR=String(e); render(); }
  await poll();
};
$('btnQuit').onclick=async()=>{ ended=true; render(); try{await post('/api/shutdown',{});}catch(_){} };

window.addEventListener('keydown', e=>{
  if(e.code==='Escape' && focusPanel>0){ closeFocus(); return; }
  const inField=document.activeElement && /^(INPUT|SELECT|TEXTAREA)$/.test(document.activeElement.tagName);
  if(inField) return;
  if(e.key==='1'){ focusPanel===1?closeFocus():openFocus(1); return; }
  if(e.key==='2'){ focusPanel===2?closeFocus():openFocus(2); return; }
  if(e.key==='3'){ focusPanel===3?closeFocus():openFocus(3); return; }
  if(e.code==='Space' && focusPanel===0){
    e.preventDefault();
    if(activeTab==='ranging') $('btnShotR').click();
    else $('btnShotP').click();
  }
});

poll(); setInterval(poll, 700);
</script>
</body>
</html>
"""


def create_http_server(
    app: UnifiedDemoApp,
    host: str = "127.0.0.1",
    port: int = 8768,
    *,
    mtx_host: str = "127.0.0.1",
    mtx_port: int = 8889,
) -> ThreadingHTTPServer:
    def _get_live_jpg(h) -> None:
        _, jpg = app.cam.get_preview("main")
        send_jpg(h, jpg)

    def _get_depth_jpg(h) -> None:
        with app.depth.lock:
            jpg = app.depth.latest_jpg
        send_jpg(h, jpg)

    def _get_remote_jpg(h) -> None:
        with app.remote_relay.lock:
            jpg = app.remote_relay.latest_jpg
        send_jpg(h, jpg)

    def _post_active_tab(h, body: dict[str, Any]) -> None:
        tab = app.set_active_tab(str(body.get("tab", "ranging")))
        send_json(h, {"ok": True, "active_tab": tab})

    def _post_remote_cam(h, body: dict[str, Any]) -> None:
        res = app.set_remote_cam(
            url=body.get("url") if "url" in body else None,
            enabled=body.get("enabled") if "enabled" in body else None,
        )
        send_json(h, {"ok": True, "remote_cam": res})

    def _get_ranging_csv(h) -> None:
        p = app.out_dir / "measurements.csv"
        b = p.read_bytes() if p.is_file() else b"id,time_local,z_lf_m,z_ref_m,error_m\n"
        send_bytes(h, 200, "text/csv; charset=utf-8", b)

    def _get_perception_csv(h) -> None:
        p = app.usaf_out_dir / "table10_measurements.csv"
        b = p.read_bytes() if p.is_file() else b"id,time_local,usaf_id,mtf,z_ref_m\n"
        send_bytes(h, 200, "text/csv; charset=utf-8", b)

    def _get_ranging_depth_shot(h) -> None:
        path = urlparse(h.path).path
        if not path.endswith(".jpg"):
            h.send_error(404); return
        st_id = path[len("/ranging/depth_shot/") : -len(".jpg")]
        if not st_id or "/" in st_id or "\\" in st_id or ".." in st_id:
            h.send_error(400); return
        jpg = app.get_ranging_depth_shot(st_id)
        if jpg is None:
            h.send_error(404); return
        send_jpg(h, jpg)

    def _get_perception_shot(h) -> None:
        path = urlparse(h.path).path
        if not path.endswith(".jpg"):
            h.send_error(404); return
        st_id = path[len("/perception/shot/") : -len(".jpg")]
        if not st_id or "/" in st_id or "\\" in st_id or ".." in st_id:
            h.send_error(400); return
        jp = app.usaf_out_dir / st_id / "shot_overlay.jpg"
        try:
            jpg = jp.read_bytes()
        except FileNotFoundError:
            h.send_error(404); return
        send_jpg(h, jpg)

    def _post_depth_config(h, body: dict[str, Any]) -> None:
        if "mode" in body:
            app.depth.set_mode(str(body["mode"]))
        if "blend_gray" in body:
            app.depth.set_blend_gray(bool(body["blend_gray"]))
        send_json(h, {"ok": True, "depth": app.depth.status()})

    def _post_preview_config(h, body: dict[str, Any]) -> None:
        if not isinstance(body, dict):
            send_json(h, {"ok": False, "error": "request body must be a JSON object"}, code=400)
            return
        try:
            show_box = b1v.parse_strict_bool(body, "show_guide_box", False)
        except (TypeError, ValueError) as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)
            return
        if app.cam is not None:
            app.cam.set_show_guide_box(show_box)
        send_json(h, {"ok": True, "show_guide_box": bool(app.cam.get_show_guide_box()) if app.cam is not None else False})

    def _post_ranging_capture(h, body: dict[str, Any]) -> None:
        try:
            mref_val, mode = b1v.parse_capture_body(body, default_mode=app.ranging.default_mode)
        except (TypeError, ValueError, OverflowError) as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)
            return
        res = app.ranging.capture_and_measure(manual_ref_m=mref_val, mode=mode)
        send_json(h, res, code=200 if res.get("ok") else 409)

    def _post_ranging_cancel_capture(h, _body: dict[str, Any]) -> None:
        res = app.ranging.cancel_active_capture_shot()
        send_json(h, res, code=200 if res.get("ok") else int(res.get("http_status", 409)))

    def _post_ranging_undo(h, _body: dict[str, Any]) -> None:
        res = app.ranging.undo_last()
        send_json(h, res, code=200 if res.get("ok") else 409)

    def _post_ranging_anchor_start(h, body: dict[str, Any]) -> None:
        try:
            params = b1v.parse_anchor_start_body(
                body,
                default_mode="smart_steady",
                default_adaptive=True,
                default_n_shots=4,
                default_interval_s=1.0,
                default_max_se_mpx=0.65,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)
            return
        res = app.ranging.start_anchor_job(**params)
        send_json(h, res, code=200 if res.get("ok") else int(res.get("http_status", 409)))

    def _post_ranging_anchor_cancel(h, _body: dict[str, Any]) -> None:
        res = app.ranging.cancel_anchor_job()
        send_json(h, res, code=200 if res.get("ok") else 409)

    def _post_perception_capture(h, body: dict[str, Any]) -> None:
        try:
            if not isinstance(body, dict):
                raise ValueError("request body must be a JSON object")
            mref_val = b1v.parse_strict_float(body, "manual_ref_m", None)
            raw_mode = body.get("mode", app.perception.default_mode)
            if not isinstance(raw_mode, str) or not raw_mode.strip():
                raise ValueError("无效的采集模式")
            mode = raw_mode.strip()
            raw_uov = body.get("usaf_override", "auto")
            if not isinstance(raw_uov, str):
                raise ValueError("usaf_override must be a string")
            uov = raw_uov
            if mref_val is not None and not 10.0 <= mref_val <= 200.0:
                raise ValueError("参考距离须在 10–200 m 内")
            if mode not in {"fast", "steady3", "steady5", "steady10"}:
                raise ValueError("无效的采集模式")
        except (TypeError, ValueError, OverflowError) as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400); return
        res = app.perception.capture_and_measure(manual_ref_m=mref_val, mode=mode, usaf_override=uov)
        send_json(h, res, code=200 if res.get("ok") else 409)

    def _post_perception_set_hint(h, body: dict[str, Any]) -> None:
        xn, yn = body.get("x_norm"), body.get("y_norm")
        res = app.perception.set_click_hint(float(xn) if xn is not None else None, float(yn) if yn is not None else None)
        send_json(h, res, code=200 if res.get("ok") else 400)

    def _post_perception_undo(h, _body: dict[str, Any]) -> None:
        res = app.perception.undo_last()
        send_json(h, res, code=200 if res.get("ok") else 409)

    def _post_exposure(h, body: dict[str, Any]) -> None:
        try:
            exp_ms = int(round(float(body["exp_ms"])))
            if not 5 <= exp_ms <= 500:
                raise ValueError
        except (KeyError, TypeError, ValueError):
            send_json(h, {"ok": False, "error": "曝光须在 5–500 ms"}, code=400); return
        res = app.set_exposure_shared(exp_ms)
        send_json(h, res, code=200 if res.get("ok") else 409)

    def _post_capture_white(h, body: dict[str, Any]) -> None:
        if not isinstance(body, dict):
            send_json(h, {"ok": False, "error": "request body must be a JSON object"}, code=400)
            return
        try:
            n_f = b1v.parse_strict_int(body, "n_frames", 5)
            if not 1 <= n_f <= 20:
                raise ValueError("n_frames must be in [1, 20]")
            allow_ow = b1v.parse_strict_bool(body, "allow_overwrite", False)
        except (TypeError, ValueError) as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)
            return
        res = app.capture_white_shared(n_frames=n_f, allow_overwrite=allow_ow)
        send_json(h, res, code=200 if res.get("ok") else int(res.get("http_status", 409)))

    srv = create_viewer_server(
        host,
        port,
        get_routes={
            "/": lambda h: send_html(h, HTML_PAGE),
            "/index.html": lambda h: send_html(h, HTML_PAGE),
            "/api/status": lambda h: send_json(h, app.status()),
            "/api/lidar_live": lambda h: send_json(h, app.live_lidar.status()),
            "/snap/live.jpg": _get_live_jpg,
            "/snap/depth.jpg": _get_depth_jpg,
            "/snap/remote.jpg": _get_remote_jpg,
            "/stream/live.mjpg": lambda h: stream_mjpg(
                h, app.cam.cond, lambda: app.cam.frame_seq, lambda: app.cam.latest_jpg, app.cam.stop_event
            ),
            "/stream/depth.mjpg": lambda h: stream_mjpg(
                h, app.depth.cond, lambda: app.depth.frame_seq, lambda: app.depth.latest_jpg, app.depth.stop_event
            ),
            "/stream/remote.mjpg": lambda h: stream_mjpg(
                h,
                app.remote_relay.cond,
                lambda: app.remote_relay.frame_seq,
                lambda: app.remote_relay.latest_jpg,
                app.remote_relay.stop_event,
            ),
            "/ranging/measurements.csv": _get_ranging_csv,
            "/perception/table10_measurements.csv": _get_perception_csv,
            "/ranging/depth_shot/": _get_ranging_depth_shot,
            "/perception/shot/": _get_perception_shot,
        },
        post_routes={
            "/api/active_tab": _post_active_tab,
            "/api/remote_cam": _post_remote_cam,
            "/api/depth_config": _post_depth_config,
            "/api/preview_config": _post_preview_config,
            "/api/exposure": _post_exposure,
            "/api/capture_white": _post_capture_white,
            "/api/ranging/capture": _post_ranging_capture,
            "/api/ranging/cancel_capture": _post_ranging_cancel_capture,
            "/api/ranging/undo": _post_ranging_undo,
            "/api/ranging/anchor_start": _post_ranging_anchor_start,
            "/api/ranging/anchor_cancel": _post_ranging_anchor_cancel,
            "/api/perception/capture": _post_perception_capture,
            "/api/perception/set_hint": _post_perception_set_hint,
            "/api/perception/undo": _post_perception_undo,
        },
        on_shutdown=lambda: app.shutdown(),
        register_shutdown=True,
        shutdown_delay_s=0.1,
    )

    _base_cls = srv.RequestHandlerClass

    def _proxy_mtx(handler, method: str) -> None:
        upstream_path = handler.path[len("/mtx") :] or "/"
        raw_len = int(handler.headers.get("Content-Length", "0") or "0")
        body = handler.rfile.read(raw_len) if raw_len > 0 else None
        fwd_hdrs: dict[str, str] = {}
        for k in ("Content-Type", "Accept", "If-Match", "Authorization"):
            v = handler.headers.get(k)
            if v is not None:
                fwd_hdrs[k] = v
        conn: http.client.HTTPConnection | None = None
        try:
            conn = http.client.HTTPConnection(mtx_host, int(mtx_port), timeout=10)
            conn.request(method, upstream_path, body=body, headers=fwd_hdrs)
            resp = conn.getresponse()
            data = resp.read()
            handler.send_response(resp.status)
            for k, v in resp.getheaders():
                kl = k.lower()
                if kl in ("transfer-encoding", "connection", "content-length", "keep-alive"):
                    continue
                if kl == "location":
                    if v.startswith("/"):
                        v = "/mtx" + v
                    elif v.startswith(f"http://{mtx_host}:{int(mtx_port)}/"):
                        v = "/mtx/" + v[len(f"http://{mtx_host}:{int(mtx_port)}/") :]
                handler.send_header(k, v)
            handler.send_header("Cache-Control", "no-store")
            if resp.status != 204:
                handler.send_header("Content-Length", str(len(data)))
            handler.end_headers()
            if resp.status != 204 and data:
                handler.wfile.write(data)
        except Exception as exc:
            msg = f"MediaMTX proxy error: {exc}".encode("utf-8", errors="ignore")
            handler.send_response(503)
            handler.send_header("Content-Type", "text/plain; charset=utf-8")
            handler.send_header("Cache-Control", "no-store")
            handler.send_header("Content-Length", str(len(msg)))
            handler.end_headers()
            handler.wfile.write(msg)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    class _DemoHandler(_base_cls):
        def do_GET(self) -> None:
            if urlparse(self.path).path.startswith("/mtx/"):
                _proxy_mtx(self, "GET")
                return
            super().do_GET()

        def do_POST(self) -> None:
            if urlparse(self.path).path.startswith("/mtx/"):
                _proxy_mtx(self, "POST")
                return
            super().do_POST()

        def do_OPTIONS(self) -> None:
            if urlparse(self.path).path.startswith("/mtx/"):
                _proxy_mtx(self, "OPTIONS")
                return
            self.send_response(204)
            self.send_header("Allow", "GET, POST, OPTIONS")
            self.end_headers()

        def do_PATCH(self) -> None:
            if urlparse(self.path).path.startswith("/mtx/"):
                _proxy_mtx(self, "PATCH")
                return
            self.send_error(405)

        def do_DELETE(self) -> None:
            if urlparse(self.path).path.startswith("/mtx/"):
                _proxy_mtx(self, "DELETE")
                return
            self.send_error(405)

    srv.RequestHandlerClass = _DemoHandler
    return srv


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified 9x9 Light-Field Demo Viewer (Ranging + Live Depth + Perception MTF)")
    ap.add_argument("--out-dir", type=str, default=r"D:\20261208_m9_4f_demo")
    ap.add_argument("--usaf-out-dir", type=str, default="")
    ap.add_argument("--port", type=int, default=8768)
    ap.add_argument("--exp-ms", type=int, default=30)
    ap.add_argument("--lidar-frames", type=int, default=3)
    ap.add_argument("--lidar-power", type=int, default=45)
    ap.add_argument("--centers", type=str, default="")
    ap.add_argument("--dark-dir", type=str, default="")
    ap.add_argument("--white", type=str, default="")
    ap.add_argument("--calib", type=str, default="")
    ap.add_argument("--spec", type=str, default="")
    ap.add_argument("--tmpl", type=str, default="")
    ap.add_argument("--model-dir", type=str, default="")
    ap.add_argument("--ranging-mode", type=str, default="smart_steady", choices=("smart_steady", "fast", "steady5", "steady10", "steady15"))
    ap.add_argument("--usaf-mode", type=str, default="fast", choices=("fast", "steady3", "steady5", "steady10"))
    ap.add_argument("--depth-mode", type=str, default="live", choices=("live", "on_capture"))
    ap.add_argument("--depth-fps", type=float, default=2.5)
    ap.add_argument("--disp-vmin", type=float, default=-0.50)
    ap.add_argument("--disp-vmax", type=float, default=2.80)
    ap.add_argument("--remote-cam-url", type=str, default="")
    ap.add_argument("--mediamtx-port", type=int, default=8889)
    ap.add_argument("--no-lidar", action="store_true")
    ap.add_argument("--no-depth-gpu", action="store_true")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    app = UnifiedDemoApp(
        out_dir=pathlib.Path(args.out_dir),
        usaf_out_dir=pathlib.Path(args.usaf_out_dir) if args.usaf_out_dir else None,
        exp_ms=args.exp_ms,
        lidar_frames=args.lidar_frames,
        lidar_power=args.lidar_power,
        centers_path=pathlib.Path(args.centers) if args.centers else None,
        dark_dir=pathlib.Path(args.dark_dir) if args.dark_dir else None,
        white_path=pathlib.Path(args.white) if args.white else None,
        calib_path=pathlib.Path(args.calib) if args.calib else None,
        spec_path=pathlib.Path(args.spec) if args.spec else None,
        tmpl_path=pathlib.Path(args.tmpl) if args.tmpl else None,
        model_dir=pathlib.Path(args.model_dir) if args.model_dir else None,
        ranging_mode=args.ranging_mode,
        usaf_mode=args.usaf_mode,
        depth_mode=args.depth_mode,
        depth_fps=args.depth_fps,
        disp_vmin=args.disp_vmin,
        disp_vmax=args.disp_vmax,
        remote_cam_url=args.remote_cam_url,
        use_lidar=not args.no_lidar,
        disable_depth_gpu=args.no_depth_gpu,
        mock=args.mock,
    )
    srv = create_http_server(app, "127.0.0.1", int(args.port), mtx_port=int(args.mediamtx_port))
    print(
        f"LF_9X9_DEMO_VIEWER_READY http://127.0.0.1:{args.port} "
        f"out_dir={args.out_dir} usaf_out_dir={app.usaf_out_dir} depth={app.depth.backend_kind}",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main()
