"""Self-contained circular target detector, 13x13 cross-9 view sampler, and TargetMeter.

Extracted from ``archive/scripts_202610_circle_v5`` so ``circle_depth_viewer.py`` and
``capture_circle_exposure_sequence.py`` run cleanly in wheel and flat-folder deployments
without depending on ``archive/``.
"""

from __future__ import annotations

import json
import pathlib
import sys
from types import SimpleNamespace
from typing import Any, Callable

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import least_squares

RAW_SHAPE = (7000, 9344)
N_ANGULAR = 13
VIEW_OFFSETS = [(-2, 0), (-1, 0), (0, -2), (0, -1), (0, 0), (0, 1), (0, 2), (1, 0), (2, 0)]
PHASES = [(x, y) for x in range(4) for y in range(4)]


def read_mono8(path: str | pathlib.Path) -> np.ndarray:
    p = pathlib.Path(path)
    if p.suffix.lower() == ".bmp":
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None or img.shape != RAW_SHAPE:
            raise ValueError(f"Invalid BMP shape: {p} -> {None if img is None else img.shape}")
        return img
    size = int(np.prod(RAW_SHAPE))
    data = np.fromfile(p, dtype=np.uint8)
    if data.size != size:
        raise ValueError(f"Invalid RAW byte count: {p}: {data.size} != {size}")
    return data.reshape(RAW_SHAPE)


def build_sampling_maps(
    centers_yx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    center_y = centers_yx[..., 0]
    center_x = centers_yx[..., 1]
    rows, cols = np.indices(centers_yx.shape[:2])
    design = np.column_stack([np.ones(rows.size), cols.ravel(), rows.ravel()])
    bx = np.linalg.lstsq(design, centers_yx[..., 1].ravel(), rcond=None)[0]
    by = np.linalg.lstsq(design, centers_yx[..., 0].ravel(), rcond=None)[0]
    col_unit = np.asarray([bx[1], by[1]], dtype=np.float64)
    row_unit = np.asarray([bx[2], by[2]], dtype=np.float64)
    col_unit /= np.linalg.norm(col_unit)
    row_unit /= np.linalg.norm(row_unit)
    maps_x, maps_y = [], []
    for dv, du in VIEW_OFFSETS:
        maps_x.append(center_x + du * col_unit[0] + dv * row_unit[0])
        maps_y.append(center_y + du * col_unit[1] + dv * row_unit[1])
    return np.asarray(maps_x, np.float32), np.asarray(maps_y, np.float32), col_unit, row_unit


def extract_views(raw: np.ndarray, maps_x: np.ndarray, maps_y: np.ndarray) -> np.ndarray:
    raw_f = raw.astype(np.float32, copy=False)
    out = np.empty_like(maps_x, dtype=np.float32)
    for i in range(len(VIEW_OFFSETS)):
        out[i] = cv2.remap(
            raw_f,
            maps_x[i],
            maps_y[i],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    return out


def locate_disk(view: np.ndarray) -> np.ndarray:
    h, w = view.shape
    x0, x1 = int(0.26 * w), int(0.69 * w)
    y0, y1 = int(0.22 * h), int(0.77 * h)
    crop = view[y0:y1, x0:x1]
    lo, hi = np.percentile(crop, [5, 90])
    scaled = np.clip((crop - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    scaled = cv2.GaussianBlur(scaled, (5, 5), 1.0)
    circles = cv2.HoughCircles(
        scaled,
        cv2.HOUGH_GRADIENT,
        1,
        30,
        param1=80,
        param2=40,
        minRadius=45,
        maxRadius=120,
    )
    if circles is None:
        raise ValueError("No disk found in the fixed target ROI")
    seed = circles[0, 0].astype(float)
    seed[:2] += [x0, y0]
    theta = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    radii = np.arange(45.0, 122.0, 0.25)
    xy = seed[None, None, :2] + np.column_stack([np.cos(theta), np.sin(theta)])[:, None] * radii[None, :, None]
    radial = map_coordinates(np.asarray(view, float), [xy[..., 1], xy[..., 0]], order=1)
    profile = gaussian_filter1d(np.mean(radial, axis=0), 2.0)
    seed[2] = radii[np.argmax(-np.gradient(profile))]
    return seed


def measure_disk(
    view: np.ndarray,
    seed: np.ndarray | list[float] | None = None,
    n_angles: int = 720,
) -> dict[str, Any]:
    seed_arr = locate_disk(view) if seed is None else np.asarray(seed, float).copy()
    theta = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    unit = np.column_stack([np.cos(theta), np.sin(theta)])
    delta = np.arange(-6.0, 6.0001, 0.125)
    params = seed_arr.copy()
    image = np.asarray(view, np.float64)
    selected = np.empty((0, 2), dtype=np.float64)
    valid = np.zeros(n_angles, dtype=bool)
    contrast = np.zeros(n_angles, dtype=np.float64)
    fit = None
    for _ in range(3):
        radial = params[2] + delta
        pts = params[None, None, :2] + unit[:, None] * radial[None, :, None]
        profile = map_coordinates(image, [pts[..., 1], pts[..., 0]], order=1, mode="nearest")
        smooth = gaussian_filter1d(profile, 0.6 / 0.125, axis=1)
        gradient = -np.gradient(smooth, 0.125, axis=1)
        idx = np.argmax(gradient, axis=1)
        idx = np.clip(idx, 1, len(delta) - 2)
        rows = np.arange(n_angles)
        left, peak, right = gradient[rows, idx - 1], gradient[rows, idx], gradient[rows, idx + 1]
        denom = left - 2 * peak + right
        sub = np.divide(0.5 * (left - right), denom, out=np.zeros_like(denom), where=np.abs(denom) > 1e-10)
        sub = np.clip(sub, -0.75, 0.75)
        r = params[2] + delta[idx] + sub * 0.125
        edge = params[:2] + unit * r[:, None]
        contrast = np.median(profile[:, :12], axis=1) - np.median(profile[:, -12:], axis=1)
        valid = (
            (idx > 8)
            & (idx < len(delta) - 9)
            & (contrast > max(2.0, 0.20 * np.median(contrast)))
            & (peak > 1.0)
        )
        if valid.sum() < n_angles * 0.7:
            raise ValueError(f"Insufficient disk edge coverage: {valid.sum()}/{n_angles}")
        selected = edge[valid]
        fit = least_squares(
            lambda p: np.linalg.norm(selected - p[:2], axis=1) - p[2],
            params,
            loss="soft_l1",
            f_scale=0.25,
            max_nfev=60,
            bounds=(seed_arr - [5, 5, 6], seed_arr + [5, 5, 6]),
            ftol=1e-11,
            xtol=1e-11,
            gtol=1e-11,
        )
        params = fit.x
    residual = np.linalg.norm(selected - params[:2], axis=1) - params[2]
    coverage = float(valid.mean())
    rms = float(np.sqrt(np.mean(residual**2)))
    ok = bool(
        fit is not None
        and fit.success
        and coverage >= 0.85
        and rms < 1.0
        and np.max(abs(params - seed_arr)) < 4.9
    )
    return dict(
        cx=float(params[0]),
        cy=float(params[1]),
        radius=float(params[2]),
        coverage=coverage,
        edge_rms=rms,
        contrast=float(np.median(contrast[valid])),
        valid=ok,
        edge_xy=selected,
        seed=seed_arr,
    )


def locate_anywhere(view: np.ndarray) -> dict[str, Any]:
    """Use the established detector first; search the full view if it cannot validate a disk."""
    try:
        measured = measure_disk(view)
        if measured["valid"]:
            return measured
    except ValueError:
        pass
    lo, hi = np.percentile(view, [5, 95])
    scaled = np.clip((view - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    circles = cv2.HoughCircles(
        cv2.GaussianBlur(scaled, (5, 5), 1),
        cv2.HOUGH_GRADIENT,
        1,
        35,
        param1=80,
        param2=40,
        minRadius=40,
        maxRadius=135,
    )
    if circles is None:
        raise ValueError("No target found across the full view")
    valid = []
    for cx, cy, r in circles[0][:12]:
        for radius in [r, 0.75 * r]:
            if min(cx - radius, cy - radius, view.shape[1] - 1 - cx - radius, view.shape[0] - 1 - cy - radius) < 7:
                continue
            try:
                m = measure_disk(view, [cx, cy, radius])
                if m["valid"]:
                    valid.append(m)
            except ValueError:
                pass
    if not valid:
        raise ValueError("No geometrically valid bright-disk edge in the full view")
    return min(valid, key=lambda m: m["edge_rms"])


def crop_origin(cx: float, cy: float, h: int, w: int, size: int = 512) -> tuple[int, int]:
    return (
        max(0, min(w - size, int(round(cx)) - size // 2)),
        max(0, min(h - size, int(round(cy)) - size // 2)),
    )


def predict_phases(
    model: Any,
    stack: np.ndarray,
    circle: list[float] | tuple[float, float, float],
    batch_size: int = 2,
    check_batch: bool = False,
    phase_offsets: list[tuple[int, int]] | None = None,
) -> tuple[list[float], list[dict[str, Any]] | None]:
    import torch
    import torch.nn.functional as F

    if stack.shape != (9, 512, 512) or stack.dtype != np.float32:
        raise ValueError(f"Expected float32 stack of shape (9, 512, 512), got {stack.shape} {stack.dtype}")
    cx, cy, rad = circle
    x = torch.from_numpy(stack)[None, :, None].repeat(1, 1, 3, 1, 1).cuda()
    padded = F.pad(x.view(1, 27, 512, 512), (3, 0, 3, 0), mode="reflect")
    yy, xx = torch.meshgrid(
        torch.arange(512, device=x.device),
        torch.arange(512, device=x.device),
        indexing="ij",
    )
    offsets_to_run = PHASES if phase_offsets is None else phase_offsets
    if not offsets_to_run or not all(0 <= dx < 4 and 0 <= dy < 4 for dx, dy in offsets_to_run):
        raise ValueError(f"Invalid phase_offsets: {offsets_to_run!r}")
    values: list[float] = []
    parity: list[dict[str, Any]] | None = None
    with torch.inference_mode():
        for start in range(0, len(offsets_to_run), batch_size):
            offsets = offsets_to_run[start : start + batch_size]
            patches = [padded[:, :, 3 - dy : 515 - dy, 3 - dx : 515 - dx].reshape(1, 9, 3, 512, 512) for dx, dy in offsets]
            batch = torch.cat(patches, 0)
            pred = model(batch)["disp"][:, 0]
            if not torch.isfinite(pred).all():
                raise ValueError("Non-finite disparity prediction from model")
            for i, (dx, dy) in enumerate(offsets):
                mask = (xx - cx - dx) ** 2 + (yy - cy - dy) ** 2 < (0.6 * rad) ** 2
                values.append(float(pred[i][mask].mean()))
                if check_batch and start == 0:
                    single = model(batch[i : i + 1])["disp"][0, 0]
                    check = dict(
                        batch_index=i,
                        roi_mean_abs_delta=float(abs(single[mask].mean() - pred[i][mask].mean())),
                        full_map_max_abs_delta=float((single - pred[i]).abs().max()),
                    )
                    if check["roi_mean_abs_delta"] >= 2e-5 or check["full_map_max_abs_delta"] >= 2e-4:
                        raise ValueError(f"Batch parity check failed: {check}")
                    if parity is None:
                        parity = []
                    parity.append(check)
    return values, parity


class TargetMeter:
    """Reuse the verified preprocessing and keep the network resident for a viewer."""

    def __init__(
        self,
        calibration: str | pathlib.Path,
        repo: str | pathlib.Path = pathlib.Path("D:/LFdisp_repro_20260924/bundle"),
    ):
        self.path = pathlib.Path(calibration)
        self.repo = pathlib.Path(repo)
        self.cal = json.loads(self.path.read_text(encoding="utf-8"))
        self.model: Any = None
        centers = np.load(self.cal["centers_file"])
        if list(centers.shape[:2]) != self.cal["view_shape_hw"]:
            raise ValueError(
                f"Centers shape {list(centers.shape[:2])} != calibrated view_shape_hw {self.cal['view_shape_hw']}"
            )
        self.mx, self.my, *_ = build_sampling_maps(centers)
        self.gain: np.ndarray | None = None
        if self.cal["method"] != "circle_pchip":
            white = extract_views(np.load(self.cal["white_file"]), self.mx, self.my)
            scale = float(np.percentile(white[white > 0], 99.95))
            gain = np.clip(white / (scale + 1e-6), 0, 1)
            self.gain = np.maximum(np.maximum(gain, 0.8 * gain[4:5]), 1e-6)

    def load_model(self) -> None:
        if self.model is not None or self.cal["method"] == "circle_pchip":
            return
        import torch

        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        src_dir = str(self.repo / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from lfdisp.lf.depth_models.lfdisp_v5 import LFDispV5Runtime  # type: ignore

        cal = self.cal
        model, cfg = LFDispV5Runtime().load_model(
            SimpleNamespace(
                config_path=pathlib.Path(cal["config"]),
                ckpt_path=pathlib.Path(cal["checkpoint"]),
                da_ckpt_dir=self.repo / "assets/models/lfdisp_v5_20260526_2/da_ckpts",
                use_visibility="config",
                gru_iters=None,
            )
        )
        if cfg.name != "V5View81PB":
            raise ValueError(f"Expected V5View81PB model config, got {cfg.name!r}")
        self.model = model.eval().cuda()

    def preview(self, raw: np.ndarray, target: list[float] | tuple[float, float, float] | None = None) -> np.ndarray:
        view = cv2.remap(raw, self.mx[4], self.my[4], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if self.gain is not None:
            view = np.rint(np.clip(view / self.gain[4] / 320, 0, 1) * 255).astype(np.uint8)
        view_bgr = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
        if target is not None:
            cx, cy, rad = target
            center = (round(cx), round(cy))
            cv2.circle(view_bgr, center, round(rad), (0, 200, 255), 2, cv2.LINE_AA)
            cv2.circle(view_bgr, center, round(0.6 * rad), (70, 230, 100), 2, cv2.LINE_AA)
            cv2.drawMarker(view_bgr, center, (70, 230, 100), cv2.MARKER_CROSS, 12, 1)
        return view_bgr

    def measure(
        self,
        raw: np.ndarray,
        raw_path: str | pathlib.Path = "",
        on_detect: Callable[[list[float]], None] | None = None,
    ) -> dict[str, Any]:
        if raw.shape != RAW_SHAPE or raw.dtype != np.uint8:
            raise ValueError("Expected 9344x7000 Mono8 RAW")
        cal = self.cal
        views = extract_views(raw, self.mx, self.my)
        target = locate_anywhere(views[4])
        cx, cy, rad = [target[k] for k in ["cx", "cy", "radius"]]
        if on_detect is not None:
            on_detect([cx, cy, rad])
        if cal["method"] == "circle_pchip":
            measured = [measure_disk(v, [cx, cy, rad]) for v in views]
            if not all(r["valid"] for r in measured):
                raise ValueError("Circle edge validation failed in one or more cross-9 views")
            xy = np.array([[r["cx"], r["cy"]] for r in measured])
            offsets = np.asarray(VIEW_OFFSETS)[:, ::-1]
            d = -float(np.sum((xy - xy[4]) * offsets) / np.sum(offsets**2))
            if not min(cal["disparity_knots"]) <= d <= max(cal["disparity_knots"]):
                raise ValueError("Disparity is outside the calibrated circle lookup; extrapolation is disabled")
            z = float(1 / PchipInterpolator(cal["disparity_knots"], cal["inverse_distance_knots"], extrapolate=False)(d))
        else:
            d, z = self._model_measure(views, cx, cy, rad)
        if not np.isfinite(z) or z <= 0:
            raise ValueError("Invalid depth")
        point = np.array([cx / (views.shape[2] - 1), cy / (views.shape[1] - 1)])
        lo, hi = np.array(cal["training_field_box_xy"])
        return dict(
            method=cal["method"],
            raw=str(raw_path),
            calibration=str(self.path),
            target_full_xy_radius=[cx, cy, rad],
            disparity=d,
            depth_m=z,
            within_training_field_box=bool(np.all((point >= lo) & (point <= hi))),
            within_intended_19p5_20p5m=bool(19.5 <= z <= 20.5),
            note="Range and field flags indicate coverage, not an accuracy certificate. No reference distance enters inference.",
        )

    def _model_measure(self, views: np.ndarray, cx: float, cy: float, rad: float) -> tuple[float, float]:
        cal = self.cal
        normalized = np.clip(views / self.gain / 320, 0, 1)
        x0, y0 = crop_origin(cx, cy, *views.shape[1:])
        stack = np.ascontiguousarray(normalized[:, y0 : y0 + 512, x0 : x0 + 512], dtype=np.float32)
        circle = [cx - x0, cy - y0, rad]
        if min(circle[0] - 0.6 * rad, circle[1] - 0.6 * rad, 511 - circle[0] - 0.6 * rad - 3, 511 - circle[1] - 0.6 * rad - 3) < 0:
            raise ValueError("Complete ROI does not fit in every inference phase")
        self.load_model()
        values, _ = predict_phases(self.model, stack, circle, 2, phase_offsets=cal["inference_offsets_xy"])
        d = float(np.mean(values))
        xn = cx / (views.shape[2] - 1)
        z = float(cal["A"] / (d - cal["C"] - cal.get("Bx", 0) * (xn - 0.5)))
        return d, z
