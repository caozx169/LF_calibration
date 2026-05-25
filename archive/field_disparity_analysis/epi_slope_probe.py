from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import tifffile as tif


@dataclass
class CornerSlope:
    corner_id: int
    center_x: float
    center_y: float
    valid_25: int
    mean_score_25: float
    x_du: float
    x_dv: float
    y_du: float
    y_dv: float
    h_slope_x_per_u: float
    h_slope_y_per_u: float
    v_slope_x_per_v: float
    v_slope_y_per_v: float
    det_valid_25: int
    det_x_du: float
    det_x_dv: float
    det_y_du: float
    det_y_dv: float
    det_h_slope_x_per_u: float
    det_v_slope_y_per_v: float
    delta_h_slope_x: float
    delta_v_slope_y: float
    ncc_valid_25: int
    ncc_h_slope_x_per_u: float
    ncc_v_slope_y_per_v: float
    ncc_delta_h_slope_x: float
    ncc_delta_v_slope_y: float


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Probe checkerboard EPI slopes from a remapped 81-view light-field stack. "
            "The script detects corners only in the center view, tracks local templates "
            "through the center 5x5 views, and fits per-corner angular slopes."
        )
    )
    parser.add_argument("--stack", type=Path, required=True, help="Input tif stack with shape (81,H,W).")
    parser.add_argument("--output-dir", type=Path, default=Path(r"debug\epi_slope_probe"))
    parser.add_argument(
        "--pattern-size",
        nargs=2,
        type=int,
        metavar=("COLS", "ROWS"),
        help="Checkerboard inner-corner size. If omitted, common sizes are tried.",
    )
    parser.add_argument("--nnum", type=int, default=9)
    parser.add_argument("--view-grid-size", type=int, default=5)
    parser.add_argument("--patch-radius", type=int, default=9)
    parser.add_argument("--search-radius", type=int, default=16)
    parser.add_argument("--max-preview-corners", type=int, default=2)
    parser.add_argument("--preview-corner-ids", nargs="*", type=int, default=None)
    parser.add_argument("--epi-half-window", type=int, default=10)
    parser.add_argument("--epi-upsample", type=int, default=10)
    return parser


def to_uint8_image(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        return image
    arr = image.astype(np.float32, copy=False)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    lo, hi = np.percentile(finite, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    return np.rint(np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)


def center_grid_viewidxs(nnum: int, grid_size: int) -> list[int]:
    start = (nnum - grid_size) // 2
    end = start + grid_size
    return [v * nnum + u for v in range(start, end) for u in range(start, end)]


def candidate_pattern_sizes() -> list[tuple[int, int]]:
    preferred = [
        (11, 8),
        (10, 7),
        (9, 6),
        (8, 6),
        (7, 6),
        (12, 8),
        (13, 9),
    ]
    broad = [(cols, rows) for cols in range(4, 15) for rows in range(4, 11)]
    seen: set[tuple[int, int]] = set()
    out: list[tuple[int, int]] = []
    for item in preferred + broad:
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out


def detect_center_corners(center_view: np.ndarray, pattern_size: tuple[int, int] | None) -> tuple[np.ndarray, tuple[int, int]]:
    gray = to_uint8_image(center_view)
    sizes = [pattern_size] if pattern_size is not None else candidate_pattern_sizes()
    flags_sb = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    for size in sizes:
        if size is None:
            continue
        ok, corners = cv2.findChessboardCornersSB(gray, size, flags=flags_sb)
        if not ok:
            ok, corners = cv2.findChessboardCorners(gray, size, flags=flags)
            if ok:
                corners = cv2.cornerSubPix(
                    gray,
                    corners,
                    winSize=(7, 7),
                    zeroZone=(-1, -1),
                    criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001),
                )
        if ok and corners is not None:
            return corners.reshape(-1, 2).astype(np.float32), size
    raise RuntimeError("Failed to detect checkerboard corners in the center view. Pass --pattern-size COLS ROWS.")


def detect_corners_with_pattern(view: np.ndarray, pattern_size: tuple[int, int]) -> np.ndarray | None:
    gray = to_uint8_image(view)
    flags_sb = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags=flags_sb)
    if not ok:
        ok, corners = cv2.findChessboardCorners(gray, pattern_size, flags=flags)
        if ok:
            corners = cv2.cornerSubPix(
                gray,
                corners,
                winSize=(7, 7),
                zeroZone=(-1, -1),
                criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001),
            )
    if not ok or corners is None:
        return None
    return corners.reshape(-1, 2).astype(np.float32)


def align_detected_corners(detected: np.ndarray, center_corners: np.ndarray) -> np.ndarray:
    if detected.shape != center_corners.shape:
        return np.full_like(center_corners, np.nan, dtype=np.float32)
    direct = detected
    reversed_order = detected[::-1]
    direct_err = float(np.nanmedian(np.linalg.norm(direct - center_corners, axis=1)))
    reversed_err = float(np.nanmedian(np.linalg.norm(reversed_order - center_corners, axis=1)))
    return reversed_order.astype(np.float32) if reversed_err < direct_err else direct.astype(np.float32)


def detect_all_view_corners(
    views: np.ndarray,
    center_corners: np.ndarray,
    center_local_idx: int,
    pattern_size: tuple[int, int],
) -> np.ndarray:
    tracks = np.full((len(center_corners), len(views), 2), np.nan, dtype=np.float32)
    tracks[:, center_local_idx, :] = center_corners
    for local_idx, view in enumerate(views):
        if local_idx == center_local_idx:
            continue
        detected = detect_corners_with_pattern(view, pattern_size)
        if detected is None:
            continue
        tracks[:, local_idx, :] = align_detected_corners(detected, center_corners)
    return tracks


def crop_patch(image: np.ndarray, center: np.ndarray, radius: int) -> np.ndarray | None:
    x = int(round(float(center[0])))
    y = int(round(float(center[1])))
    if y - radius < 0 or y + radius + 1 > image.shape[0] or x - radius < 0 or x + radius + 1 > image.shape[1]:
        return None
    return image[y - radius : y + radius + 1, x - radius : x + radius + 1]


def parabolic_peak_offset(values: np.ndarray, axis: int, pos: tuple[int, int]) -> float:
    y, x = pos
    if axis == 0:
        if y <= 0 or y >= values.shape[0] - 1:
            return 0.0
        a, b, c = float(values[y - 1, x]), float(values[y, x]), float(values[y + 1, x])
    else:
        if x <= 0 or x >= values.shape[1] - 1:
            return 0.0
        a, b, c = float(values[y, x - 1]), float(values[y, x]), float(values[y, x + 1])
    denom = a - 2.0 * b + c
    if abs(denom) < 1e-8:
        return 0.0
    return float(np.clip(0.5 * (a - c) / denom, -1.0, 1.0))


def track_template(
    target: np.ndarray,
    template: np.ndarray,
    predicted_center: np.ndarray,
    search_radius: int,
) -> tuple[np.ndarray, float] | None:
    patch_radius_y = template.shape[0] // 2
    patch_radius_x = template.shape[1] // 2
    x = int(round(float(predicted_center[0])))
    y = int(round(float(predicted_center[1])))
    x0 = max(0, x - search_radius - patch_radius_x)
    x1 = min(target.shape[1], x + search_radius + patch_radius_x + 1)
    y0 = max(0, y - search_radius - patch_radius_y)
    y1 = min(target.shape[0], y + search_radius + patch_radius_y + 1)
    search = target[y0:y1, x0:x1]
    if search.shape[0] < template.shape[0] or search.shape[1] < template.shape[1]:
        return None

    response = cv2.matchTemplate(search.astype(np.float32), template.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(response)
    peak_x = int(max_loc[0])
    peak_y = int(max_loc[1])
    dx_sub = parabolic_peak_offset(response, axis=1, pos=(peak_y, peak_x))
    dy_sub = parabolic_peak_offset(response, axis=0, pos=(peak_y, peak_x))
    center_x = x0 + peak_x + dx_sub + patch_radius_x
    center_y = y0 + peak_y + dy_sub + patch_radius_y
    return np.asarray([center_x, center_y], dtype=np.float32), float(max_val)


def fit_linear_slope(offsets: np.ndarray, values: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
    mask = valid & np.isfinite(values)
    if int(np.sum(mask)) < 2:
        return float("nan"), float("nan")
    coef = np.polyfit(offsets[mask].astype(np.float64), values[mask].astype(np.float64), deg=1)
    return float(coef[0]), float(coef[1])


def fit_plane(uv_offsets: np.ndarray, values: np.ndarray, valid: np.ndarray) -> tuple[float, float, float]:
    mask = valid & np.isfinite(values)
    if int(np.sum(mask)) < 3:
        return float("nan"), float("nan"), float("nan")
    design = np.column_stack(
        [
            np.ones(int(np.sum(mask)), dtype=np.float64),
            uv_offsets[mask, 1].astype(np.float64),
            uv_offsets[mask, 0].astype(np.float64),
        ]
    )
    coef, *_ = np.linalg.lstsq(design, values[mask].astype(np.float64), rcond=None)
    return float(coef[0]), float(coef[1]), float(coef[2])


def select_preview_ids(corners: np.ndarray, image_shape: tuple[int, int], max_count: int) -> list[int]:
    """Choose default preview corners near the image center instead of board-order edge corners."""
    if len(corners) == 0 or max_count <= 0:
        return []
    center = np.asarray([image_shape[1] * 0.5, image_shape[0] * 0.5], dtype=np.float32)
    dist = np.sqrt(np.sum((corners - center[None, :]) ** 2, axis=1))
    return np.argsort(dist)[:max_count].astype(int).tolist()


def write_simple_epi_slices(
    views_uint8: list[np.ndarray],
    corners: np.ndarray,
    tracks: np.ndarray,
    slopes: list[CornerSlope],
    preview_ids: list[int],
    output_dir: Path,
    half_window: int,
    upsample: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    scale = max(1, int(upsample))

    def normalize_epi(epi: np.ndarray) -> np.ndarray:
        arr = epi.astype(np.float32)
        lo, hi = np.percentile(arr, [1.0, 99.0])
        if hi <= lo:
            hi = lo + 1.0
        return np.rint(np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)

    def upsample_and_draw(epi: np.ndarray, slope: float, angular_offsets: np.ndarray) -> np.ndarray:
        epi_u8 = normalize_epi(epi)
        if scale > 1:
            epi_u8 = cv2.resize(
                epi_u8,
                (epi_u8.shape[1] * scale, epi_u8.shape[0] * scale),
                interpolation=cv2.INTER_NEAREST,
            )
        canvas = cv2.cvtColor(epi_u8, cv2.COLOR_GRAY2BGR)
        if np.isfinite(slope):
            pts: list[tuple[int, int]] = []
            for row_idx, offset in enumerate(angular_offsets):
                col = half_window + slope * float(offset)
                x_draw = int(round((col + 0.5) * scale))
                y_draw = int(round((row_idx + 0.5) * scale))
                pts.append((x_draw, y_draw))
            cv2.polylines(canvas, [np.asarray(pts, dtype=np.int32)], False, (0, 0, 255), 1, cv2.LINE_AA)
        return canvas

    for corner_id in preview_ids:
        if corner_id < 0 or corner_id >= len(corners):
            continue
        corner = corners[corner_id]
        x = int(round(float(corner[0])))
        y = int(round(float(corner[1])))
        h, w = views_uint8[0].shape
        y0 = max(0, y - half_window)
        y1 = min(h, y + half_window + 1)
        x0 = max(0, x - half_window)
        x1 = min(w, x + half_window + 1)
        if (y1 - y0) != 2 * half_window + 1 or (x1 - x0) != 2 * half_window + 1:
            continue
        horizontal_ids = [10, 11, 12, 13, 14]
        vertical_ids = [2, 7, 12, 17, 22]
        angular_offsets = np.asarray([-2, -1, 0, 1, 2], dtype=np.float32)
        xu_rows: list[np.ndarray] = []
        for idx in horizontal_ids:
            point = tracks[corner_id, idx]
            yi = y if not np.all(np.isfinite(point)) else int(round(float(point[1])))
            yi = min(max(yi, 0), h - 1)
            xu_rows.append(views_uint8[idx][yi, x0:x1])
        yv_rows: list[np.ndarray] = []
        for idx in vertical_ids:
            point = tracks[corner_id, idx]
            xi = x if not np.all(np.isfinite(point)) else int(round(float(point[0])))
            xi = min(max(xi, 0), w - 1)
            yv_rows.append(views_uint8[idx][y0:y1, xi])
        if len(xu_rows) != len(horizontal_ids) or len(yv_rows) != len(vertical_ids):
            continue
        xu_epi = np.stack(xu_rows, axis=0)
        yv_epi = np.stack(yv_rows, axis=0)
        xu_canvas = upsample_and_draw(xu_epi, slopes[corner_id].h_slope_x_per_u, angular_offsets)
        yv_canvas = upsample_and_draw(yv_epi, slopes[corner_id].v_slope_y_per_v, angular_offsets)
        cv2.imwrite(str(output_dir / f"corner_{corner_id:04d}_xu_epi.png"), xu_canvas)
        cv2.imwrite(str(output_dir / f"corner_{corner_id:04d}_yv_epi.png"), yv_canvas)


def main() -> None:
    args = build_parser().parse_args()
    stack = tif.imread(args.stack)
    if stack.ndim != 3:
        raise ValueError(f"Expected a 3D tif stack, got shape {stack.shape}")
    expected_views = args.nnum * args.nnum
    if stack.shape[0] != expected_views:
        raise ValueError(f"Expected {expected_views} views on axis 0, got shape {stack.shape}")

    viewidxs = center_grid_viewidxs(args.nnum, args.view_grid_size)
    views = stack[viewidxs].astype(np.float32, copy=False)
    center_viewidx = (args.nnum // 2) * args.nnum + args.nnum // 2
    center_local_idx = viewidxs.index(center_viewidx)
    center_view = views[center_local_idx]
    corners, pattern_size = detect_center_corners(
        center_view,
        tuple(args.pattern_size) if args.pattern_size is not None else None,
    )
    det_tracks = detect_all_view_corners(views, corners, center_local_idx, pattern_size)

    uv_pairs = np.asarray([divmod(viewidx, args.nnum) for viewidx in viewidxs], dtype=np.float32)
    center_uv = np.asarray(divmod(center_viewidx, args.nnum), dtype=np.float32)
    uv_offsets = uv_pairs - center_uv[None, :]

    tracks = np.full((len(corners), len(viewidxs), 2), np.nan, dtype=np.float32)
    scores = np.full((len(corners), len(viewidxs)), np.nan, dtype=np.float32)
    tracks[:, center_local_idx, :] = corners
    scores[:, center_local_idx] = 1.0

    center_uint8 = to_uint8_image(center_view)
    view_uint8 = [to_uint8_image(view) for view in views]
    for corner_id, corner in enumerate(corners):
        template = crop_patch(center_uint8, corner, args.patch_radius)
        if template is None:
            continue
        for local_idx in range(len(viewidxs)):
            if local_idx == center_local_idx:
                continue
            tracked = track_template(
                view_uint8[local_idx],
                template,
                predicted_center=corner,
                search_radius=args.search_radius,
            )
            if tracked is None:
                continue
            point, score = tracked
            tracks[corner_id, local_idx] = point
            scores[corner_id, local_idx] = score

    rows: list[CornerSlope] = []
    h_ids = np.asarray([10, 11, 12, 13, 14], dtype=np.int32)
    v_ids = np.asarray([2, 7, 12, 17, 22], dtype=np.int32)
    for corner_id, corner in enumerate(corners):
        valid = np.all(np.isfinite(tracks[corner_id]), axis=1)
        det_valid = np.all(np.isfinite(det_tracks[corner_id]), axis=1)
        x_values = tracks[corner_id, :, 0] - corner[0]
        y_values = tracks[corner_id, :, 1] - corner[1]
        det_x_values = det_tracks[corner_id, :, 0] - corner[0]
        det_y_values = det_tracks[corner_id, :, 1] - corner[1]
        _x0, x_du, x_dv = fit_plane(uv_offsets, x_values, valid)
        _y0, y_du, y_dv = fit_plane(uv_offsets, y_values, valid)
        _det_x0, det_x_du, det_x_dv = fit_plane(uv_offsets, det_x_values, det_valid)
        _det_y0, det_y_du, det_y_dv = fit_plane(uv_offsets, det_y_values, det_valid)
        h_valid = valid[h_ids]
        v_valid = valid[v_ids]
        det_h_valid = det_valid[h_ids]
        det_v_valid = det_valid[v_ids]
        h_offsets = uv_offsets[h_ids, 1]
        v_offsets = uv_offsets[v_ids, 0]
        h_slope_x, _ = fit_linear_slope(h_offsets, x_values[h_ids], h_valid)
        h_slope_y, _ = fit_linear_slope(h_offsets, y_values[h_ids], h_valid)
        v_slope_x, _ = fit_linear_slope(v_offsets, x_values[v_ids], v_valid)
        v_slope_y, _ = fit_linear_slope(v_offsets, y_values[v_ids], v_valid)
        det_h_slope_x, _ = fit_linear_slope(h_offsets, det_x_values[h_ids], det_h_valid)
        det_h_slope_y, _ = fit_linear_slope(h_offsets, det_y_values[h_ids], det_h_valid)
        det_v_slope_x, _ = fit_linear_slope(v_offsets, det_x_values[v_ids], det_v_valid)
        det_v_slope_y, _ = fit_linear_slope(v_offsets, det_y_values[v_ids], det_v_valid)
        finite_scores = scores[corner_id, np.isfinite(scores[corner_id])]
        rows.append(
            CornerSlope(
                corner_id=corner_id,
                center_x=float(corner[0]),
                center_y=float(corner[1]),
                valid_25=int(np.sum(det_valid)),
                mean_score_25=float(np.mean(finite_scores)) if finite_scores.size else float("nan"),
                x_du=det_x_du,
                x_dv=det_x_dv,
                y_du=det_y_du,
                y_dv=det_y_dv,
                h_slope_x_per_u=det_h_slope_x,
                h_slope_y_per_u=det_h_slope_y,
                v_slope_x_per_v=det_v_slope_x,
                v_slope_y_per_v=det_v_slope_y,
                det_valid_25=int(np.sum(det_valid)),
                det_x_du=det_x_du,
                det_x_dv=det_x_dv,
                det_y_du=det_y_du,
                det_y_dv=det_y_dv,
                det_h_slope_x_per_u=det_h_slope_x,
                det_v_slope_y_per_v=det_v_slope_y,
                delta_h_slope_x=0.0 if np.isfinite(det_h_slope_x) else float("nan"),
                delta_v_slope_y=0.0 if np.isfinite(det_v_slope_y) else float("nan"),
                ncc_valid_25=int(np.sum(valid)),
                ncc_h_slope_x_per_u=h_slope_x,
                ncc_v_slope_y_per_v=v_slope_y,
                ncc_delta_h_slope_x=h_slope_x - det_h_slope_x if np.isfinite(h_slope_x) and np.isfinite(det_h_slope_x) else float("nan"),
                ncc_delta_v_slope_y=v_slope_y - det_v_slope_y if np.isfinite(v_slope_y) and np.isfinite(det_v_slope_y) else float("nan"),
            )
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "epi_corner_slopes.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(asdict(row) for row in rows)

    summary = {
        "stack": str(args.stack),
        "stack_shape": list(stack.shape),
        "viewidxs_center5x5": viewidxs,
        "center_local_idx": center_local_idx,
        "pattern_size_cols_rows": list(pattern_size),
        "corners": len(corners),
        "patch_radius": args.patch_radius,
        "search_radius": args.search_radius,
        "epi_half_window": args.epi_half_window,
        "csv": str(csv_path),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.preview_corner_ids is not None:
        preview_ids = args.preview_corner_ids
    else:
        preview_ids = select_preview_ids(corners, center_view.shape, args.max_preview_corners)
    write_simple_epi_slices(
        views_uint8=view_uint8,
        corners=corners,
        tracks=det_tracks,
        slopes=rows,
        preview_ids=preview_ids,
        output_dir=args.output_dir,
        half_window=args.epi_half_window,
        upsample=args.epi_upsample,
    )

    print(f"Detected {len(corners)} center-view corners, pattern_size={pattern_size}.")
    print(f"Wrote {csv_path}")
    print(f"Wrote simple EPI slices for corners: {preview_ids}")


if __name__ == "__main__":
    main()
