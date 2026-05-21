from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


@dataclass
class DetectionResult:
    folder: str
    bmp_name: str
    mpdat_exists: bool
    image_shape: tuple[int, int]
    method: str
    detected_points: int
    estimated_rows: int
    estimated_cols: int
    grid_occupancy: float
    spacing_px: float
    grid_rms_px: float
    grid_max_px: float
    orientation_angle_deg: float
    overlay_path: str
    warning: str


@dataclass
class PointCandidates:
    method: str
    points: np.ndarray
    radii: np.ndarray


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Probe point-board dot detection without touching production assets.")
    parser.add_argument("--input-root", type=Path, default=Path(r"E:\rawdata\20251222\pointboard"))
    parser.add_argument("--output-root", type=Path, default=Path(r"debug\pointboard_probe"))
    parser.add_argument("--max-samples", type=int, default=0, help="0 means all samples.")
    parser.add_argument("--sample-names", nargs="*", default=None, help="Optional folder names to process.")
    parser.add_argument("--preview-scale", type=float, default=0.25)
    parser.add_argument("--max-side", type=int, default=2200, help="Resize long side before detection for speed.")
    return parser


def robust_gray(path: Path, max_side: int) -> tuple[np.ndarray, float]:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    height, width = img.shape
    scale = min(1.0, float(max_side) / max(height, width))
    if scale < 1.0:
        resized = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return resized, scale
    return img, 1.0


def make_blob_detector(gray: np.ndarray) -> cv2.SimpleBlobDetector:
    height, width = gray.shape
    area = float(height * width)
    params = cv2.SimpleBlobDetector_Params()
    params.filterByColor = True
    params.blobColor = 0
    params.minThreshold = 5
    params.maxThreshold = 245
    params.thresholdStep = 8
    params.filterByArea = True
    params.minArea = max(8.0, area * 2e-6)
    params.maxArea = max(params.minArea + 1.0, area * 5e-3)
    params.filterByCircularity = True
    params.minCircularity = 0.35
    params.filterByConvexity = False
    params.filterByInertia = True
    params.minInertiaRatio = 0.2
    return cv2.SimpleBlobDetector_create(params)


def detect_blobs(gray: np.ndarray) -> PointCandidates:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(12, 12))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (0, 0), 1.2)
    detector = make_blob_detector(blurred)
    keypoints = detector.detect(blurred)
    points = np.asarray([kp.pt for kp in keypoints], dtype=np.float32)
    radii = np.asarray([kp.size * 0.5 for kp in keypoints], dtype=np.float32)
    return PointCandidates("simple_blob", points, radii)


def detect_dark_components(gray: np.ndarray) -> PointCandidates:
    blur_small = cv2.GaussianBlur(gray, (0, 0), 1.0)
    blur_large = cv2.GaussianBlur(gray, (0, 0), 8.0)
    dog = cv2.subtract(blur_large, blur_small)
    dog = cv2.normalize(dog, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, binary = cv2.threshold(dog, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    h, w = gray.shape
    area_total = h * w
    points: list[tuple[float, float]] = []
    radii: list[float] = []
    for idx in range(1, num_labels):
        x, y, bw, bh, area = stats[idx]
        if area < max(8, area_total * 1e-6) or area > area_total * 5e-3:
            continue
        ratio = max(bw, bh) / max(1, min(bw, bh))
        if ratio > 2.8:
            continue
        points.append((float(centroids[idx][0]), float(centroids[idx][1])))
        radii.append(float(np.sqrt(float(area) / np.pi)))
    return PointCandidates("dog_components", np.asarray(points, dtype=np.float32), np.asarray(radii, dtype=np.float32))


def estimate_spacing(points: np.ndarray) -> float:
    if len(points) < 4:
        return float("nan")
    sample = points
    if len(sample) > 800:
        rng = np.random.default_rng(0)
        sample = sample[rng.choice(len(sample), size=800, replace=False)]
    deltas = sample[:, None, :] - sample[None, :, :]
    dists = np.sqrt(np.sum(deltas * deltas, axis=2))
    dists[dists == 0] = np.nan
    nn = np.nanmin(dists, axis=1)
    nn = nn[np.isfinite(nn)]
    if len(nn) == 0:
        return float("nan")
    return float(np.median(nn))


def _cluster_1d(values: np.ndarray, spacing: float) -> np.ndarray:
    if len(values) == 0:
        return np.zeros((0,), dtype=np.int32)
    order = np.argsort(values)
    labels = np.zeros(len(values), dtype=np.int32)
    current = 0
    running = float(values[order[0]])
    count = 1
    labels[order[0]] = current
    threshold = max(3.0, spacing * 0.45)
    for idx in order[1:]:
        value = float(values[idx])
        if abs(value - running) > threshold:
            current += 1
            running = value
            count = 1
        else:
            running = (running * count + value) / (count + 1)
            count += 1
        labels[idx] = current
    return labels


def _fit_axis_aligned_grid(points: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray, float, float, int, int, float]:
    row_labels = _cluster_1d(points[:, 1], spacing)
    col_labels = _cluster_1d(points[:, 0], spacing)
    row_col = np.column_stack([row_labels, col_labels]).astype(np.int32)
    bins: dict[tuple[int, int], tuple[int, float]] = {}
    for idx, rc in enumerate(row_col):
        same_row = points[row_labels == rc[0], 1]
        same_col = points[col_labels == rc[1], 0]
        row_center = float(np.median(same_row))
        col_center = float(np.median(same_col))
        err = float(np.linalg.norm(points[idx] - np.asarray([col_center, row_center], dtype=np.float32)))
        key = (int(rc[0]), int(rc[1]))
        old = bins.get(key)
        if old is None or err < old[1]:
            bins[key] = (idx, err)
    keep_indices = np.asarray([value[0] for value in bins.values()], dtype=np.int32)
    kept_points = points[keep_indices]
    kept_rc = row_col[keep_indices]
    row_centers = {label: float(np.median(kept_points[kept_rc[:, 0] == label, 1])) for label in np.unique(kept_rc[:, 0])}
    col_centers = {label: float(np.median(kept_points[kept_rc[:, 1] == label, 0])) for label in np.unique(kept_rc[:, 1])}
    pred = np.asarray([[col_centers[int(rc[1])], row_centers[int(rc[0])]] for rc in kept_rc], dtype=np.float32)
    residual = np.sqrt(np.sum((pred - kept_points) ** 2, axis=1))
    rows = int(kept_rc[:, 0].max() - kept_rc[:, 0].min() + 1) if len(kept_rc) else 0
    cols = int(kept_rc[:, 1].max() - kept_rc[:, 1].min() + 1) if len(kept_rc) else 0
    occupancy = float(len(kept_points) / max(1, rows * cols))
    return kept_points, kept_rc, float(np.sqrt(np.mean(residual**2))), float(np.max(residual)), rows, cols, occupancy


def _largest_grid_component(points: np.ndarray, row_col: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep the largest 8-connected component in row/col lattice space."""
    if len(points) == 0 or len(row_col) == 0:
        return points, row_col
    cells = {(int(rc[0]), int(rc[1])): idx for idx, rc in enumerate(row_col)}
    visited: set[tuple[int, int]] = set()
    components: list[list[int]] = []
    for cell, idx in cells.items():
        if cell in visited:
            continue
        stack = [cell]
        visited.add(cell)
        component: list[int] = []
        while stack:
            current = stack.pop()
            component.append(cells[current])
            r, c = current
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    neighbor = (r + dr, c + dc)
                    if neighbor in cells and neighbor not in visited:
                        visited.add(neighbor)
                        stack.append(neighbor)
        components.append(component)
    if not components:
        return points, row_col
    keep = np.asarray(max(components, key=len), dtype=np.int32)
    return points[keep], row_col[keep]


def _filter_sparse_grid_lines(points: np.ndarray, row_col: np.ndarray, min_fraction: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    if len(points) < 12 or len(row_col) != len(points):
        return points, row_col
    rows, row_counts = np.unique(row_col[:, 0], return_counts=True)
    cols, col_counts = np.unique(row_col[:, 1], return_counts=True)
    if len(rows) < 3 or len(cols) < 3:
        return points, row_col
    min_row_count = max(2, int(np.ceil(float(np.median(row_counts)) * min_fraction)))
    min_col_count = max(2, int(np.ceil(float(np.median(col_counts)) * min_fraction)))
    good_rows = set(rows[row_counts >= min_row_count].tolist())
    good_cols = set(cols[col_counts >= min_col_count].tolist())
    keep = np.asarray([(int(rc[0]) in good_rows) and (int(rc[1]) in good_cols) for rc in row_col], dtype=bool)
    if np.sum(keep) < 12:
        return points, row_col
    return points[keep], row_col[keep]


def _filter_weak_local_support(points: np.ndarray, row_col: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reject grid cells that have too little local lattice support.

    The observed pointboard often lands on an alternating lattice after grid
    assignment, so direct +/-1 row/column support is not reliable. Instead,
    count nearby lattice support within a two-cell neighborhood and use a
    lighter threshold on the outer fitted grid boundary.
    """
    if len(points) < 12 or len(row_col) != len(points):
        return points, row_col
    cells = {(int(rc[0]), int(rc[1])) for rc in row_col}
    rows = row_col[:, 0]
    cols = row_col[:, 1]
    row_min, row_max = int(rows.min()), int(rows.max())
    col_min, col_max = int(cols.min()), int(cols.max())
    keep: list[bool] = []
    for rc in row_col:
        r, c = int(rc[0]), int(rc[1])
        same_parity_axis = (
            int((r, c - 2) in cells)
            + int((r, c + 2) in cells)
            + int((r - 2, c) in cells)
            + int((r + 2, c) in cells)
        )
        near_diagonal = (
            int((r - 1, c - 1) in cells)
            + int((r - 1, c + 1) in cells)
            + int((r + 1, c - 1) in cells)
            + int((r + 1, c + 1) in cells)
        )
        wider_diagonal = (
            int((r - 2, c - 2) in cells)
            + int((r - 2, c + 2) in cells)
            + int((r + 2, c - 2) in cells)
            + int((r + 2, c + 2) in cells)
        )
        total_support = same_parity_axis + near_diagonal + wider_diagonal
        is_outer = r in {row_min, row_max} or c in {col_min, col_max}
        if is_outer:
            keep.append(total_support >= 1 and (same_parity_axis + near_diagonal) >= 1)
        else:
            keep.append(total_support >= 2)
    keep_arr = np.asarray(keep, dtype=bool)
    if np.sum(keep_arr) < 12:
        return points, row_col
    return points[keep_arr], row_col[keep_arr]


def filter_points_by_radius(points: np.ndarray, radii: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reject candidates whose estimated radius is inconsistent with the main blob size."""
    if len(points) < 12 or len(points) != len(radii) or not np.any(np.isfinite(radii)):
        return points, radii
    valid = np.isfinite(radii) & (radii > 0)
    if np.sum(valid) < 12:
        return points, radii
    valid_radii = radii[valid]
    hist, edges = np.histogram(valid_radii, bins="auto")
    if len(hist) >= 3 and int(np.max(hist)) >= 8:
        bin_centers = (edges[:-1] + edges[1:]) * 0.5
        # Very small dark speckles can form a secondary mode. Prefer the
        # dominant mode above a conservative size floor when such a mode exists.
        min_peak_radius = max(2.5, float(np.median(valid_radii)) * 0.6)
        peak_order = np.argsort(hist)[::-1]
        peak_idx = int(peak_order[0])
        for candidate_idx in peak_order:
            if bin_centers[int(candidate_idx)] >= min_peak_radius:
                peak_idx = int(candidate_idx)
                break
        peak_center = float(bin_centers[peak_idx])
        seed_span = max(1.0, peak_center * 0.25)
        seed = valid_radii[np.abs(valid_radii - peak_center) <= seed_span]
        if len(seed) >= 8:
            center = float(np.median(seed))
            mad = float(np.median(np.abs(seed - center)))
        else:
            center = float(np.median(valid_radii))
            mad = float(np.median(np.abs(valid_radii - center)))
    else:
        center = float(np.median(valid_radii))
        mad = float(np.median(np.abs(valid_radii - center)))
    # Keep a broad band, but reject edge false positives that are noticeably
    # smaller than the dominant dot-radius cluster.
    lower = max(1.5, center - max(2.5 * mad, center * 0.22))
    upper = center + max(3.0 * mad, center * 0.65)
    keep = valid & (radii >= lower) & (radii <= upper)
    if np.sum(keep) < 12:
        return points, radii
    return points[keep], radii[keep]


def fit_grid(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float, int, int, float]:
    if len(points) < 4:
        empty = np.zeros((0, 2), dtype=np.float32)
        return empty, empty, empty, float("nan"), float("nan"), float("nan"), float("nan"), 0, 0, 0.0

    centered = points - np.mean(points, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    axes = vt.astype(np.float32)
    coords = centered @ axes.T

    spacing = estimate_spacing(coords)
    if not np.isfinite(spacing) or spacing <= 0:
        spacing = 1.0

    axis_points, axis_rc, axis_rms, axis_max, axis_rows, axis_cols, axis_occ = _fit_axis_aligned_grid(points, spacing)

    row_col = np.rint((coords - coords.min(axis=0, keepdims=True)) / spacing).astype(np.int32)
    # Collapse duplicated assignments by retaining the point closest to the bin center.
    bins: dict[tuple[int, int], tuple[int, float]] = {}
    for idx, rc in enumerate(row_col):
        center = row_col[idx].astype(np.float32) * spacing + coords.min(axis=0)
        err = float(np.linalg.norm(coords[idx] - center))
        key = (int(rc[0]), int(rc[1]))
        old = bins.get(key)
        if old is None or err < old[1]:
            bins[key] = (idx, err)

    keep_indices = np.asarray([value[0] for value in bins.values()], dtype=np.int32)
    kept_points = points[keep_indices]
    kept_rc = row_col[keep_indices]
    if len(kept_points) < 4:
        residual = np.full((len(kept_points),), np.nan)
        return kept_points, kept_rc, residual, spacing, float("nan"), float("nan"), float("nan"), 0, 0, 0.0

    lattice_xy = kept_rc[:, ::-1].astype(np.float32)
    homography, inliers = cv2.findHomography(lattice_xy, kept_points.astype(np.float32), method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if homography is not None:
        pred = cv2.perspectiveTransform(lattice_xy.reshape(-1, 1, 2), homography).reshape(-1, 2)
    else:
        design = np.column_stack([np.ones(len(kept_rc)), kept_rc[:, 0], kept_rc[:, 1]]).astype(np.float64)
        coef_x, *_ = np.linalg.lstsq(design, kept_points[:, 0].astype(np.float64), rcond=None)
        coef_y, *_ = np.linalg.lstsq(design, kept_points[:, 1].astype(np.float64), rcond=None)
        pred = np.column_stack([design @ coef_x, design @ coef_y])
    residual = np.sqrt(np.sum((pred - kept_points) ** 2, axis=1))
    rows = int(kept_rc[:, 0].max() - kept_rc[:, 0].min() + 1)
    cols = int(kept_rc[:, 1].max() - kept_rc[:, 1].min() + 1)
    occupancy = float(len(kept_points) / max(1, rows * cols))
    angle = math.degrees(math.atan2(float(axes[0, 1]), float(axes[0, 0])))
    if len(axis_points) >= 4 and (not np.isfinite(residual).all() or axis_rms < float(np.sqrt(np.mean(residual**2)))):
        axis_points, axis_rc = _largest_grid_component(axis_points, axis_rc)
        axis_points, axis_rc = _filter_sparse_grid_lines(axis_points, axis_rc)
        axis_points, axis_rc = _filter_weak_local_support(axis_points, axis_rc)
        if len(axis_points) >= 4:
            row_centers = {label: float(np.median(axis_points[axis_rc[:, 0] == label, 1])) for label in np.unique(axis_rc[:, 0])}
            col_centers = {label: float(np.median(axis_points[axis_rc[:, 1] == label, 0])) for label in np.unique(axis_rc[:, 1])}
            pred = np.asarray([[col_centers[int(rc[1])], row_centers[int(rc[0])]] for rc in axis_rc], dtype=np.float32)
            axis_residual_values = np.sqrt(np.sum((pred - axis_points) ** 2, axis=1))
            axis_rms = float(np.sqrt(np.mean(axis_residual_values**2)))
            axis_max = float(np.max(axis_residual_values))
            axis_rows = int(axis_rc[:, 0].max() - axis_rc[:, 0].min() + 1)
            axis_cols = int(axis_rc[:, 1].max() - axis_rc[:, 1].min() + 1)
            axis_occ = float(len(axis_points) / max(1, axis_rows * axis_cols))
        axis_residual = np.full((len(axis_points),), axis_rms, dtype=np.float32)
        return (
            axis_points,
            axis_rc,
            axis_residual,
            spacing,
            axis_rms,
            axis_max,
            0.0,
            axis_rows,
            axis_cols,
            axis_occ,
        )
    return (
        kept_points,
        kept_rc,
        residual.astype(np.float32),
        spacing,
        float(np.sqrt(np.mean(residual**2))),
        float(np.max(residual)),
        angle,
        rows,
        cols,
        occupancy,
    )


def draw_overlay(
    bmp_path: Path,
    points: np.ndarray,
    row_col: np.ndarray,
    scale: float,
    output_path: Path,
    preview_scale: float,
    title: str,
) -> None:
    img = cv2.imread(str(bmp_path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read image for overlay: {bmp_path}")
    draw_scale = min(1.0, preview_scale)
    if draw_scale < 1.0:
        img = cv2.resize(img, None, fx=draw_scale, fy=draw_scale, interpolation=cv2.INTER_AREA)
    factor = draw_scale / scale
    for idx, point in enumerate(points):
        x = int(round(float(point[0]) * factor))
        y = int(round(float(point[1]) * factor))
        color = (0, 255, 0)
        cv2.circle(img, (x, y), 5, color, 1, lineType=cv2.LINE_AA)
        if idx < 250:
            label = f"{int(row_col[idx, 0])},{int(row_col[idx, 1])}" if len(row_col) == len(points) else str(idx)
            cv2.putText(img, label, (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(img, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2, cv2.LINE_AA)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), img)


def try_circles_grid(gray: np.ndarray, points_hint: np.ndarray) -> PointCandidates:
    # findCirclesGrid requires a pattern size. This probe does not assume the
    # board layout, so it only tries conservative candidates inferred from bins.
    if len(points_hint) < 12:
        return PointCandidates("not_enough_points", np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32))
    _, rc, _, _, _, _, _, rows, cols, _ = fit_grid(points_hint)
    candidates: list[tuple[int, int]] = []
    for a, b in [(rows, cols), (cols, rows)]:
        if 3 <= a <= 40 and 3 <= b <= 40:
            candidates.append((a, b))
    detector = make_blob_detector(gray)
    flags = cv2.CALIB_CB_SYMMETRIC_GRID
    for rows_c, cols_c in candidates:
        ok, centers = cv2.findCirclesGrid(gray, (cols_c, rows_c), flags=flags, blobDetector=detector)
        if ok and centers is not None:
            points = centers.reshape(-1, 2).astype(np.float32)
            return PointCandidates(f"findCirclesGrid_{rows_c}x{cols_c}", points, np.full((len(points),), np.nan, dtype=np.float32))
    return PointCandidates("findCirclesGrid_failed", np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32))


def choose_points(gray: np.ndarray) -> tuple[str, np.ndarray]:
    blob_candidates = detect_blobs(gray)
    component_candidates = detect_dark_components(gray)
    candidate = max([blob_candidates, component_candidates], key=lambda item: len(item.points))
    points, radii = filter_points_by_radius(candidate.points, candidate.radii)
    grid_candidate = try_circles_grid(gray, points)
    if len(grid_candidate.points) >= max(12, int(0.8 * len(points))):
        return grid_candidate.method, grid_candidate.points
    if len(points) == 0 and len(grid_candidate.points) > 0:
        return grid_candidate.method, grid_candidate.points
    return candidate.method, points


def iter_folders(input_root: Path, sample_names: Iterable[str] | None, max_samples: int) -> list[Path]:
    if sample_names:
        folders = [input_root / name for name in sample_names]
    else:
        folders = sorted([path for path in input_root.iterdir() if path.is_dir()])
    if max_samples > 0:
        folders = folders[:max_samples]
    return folders


def process_folder(folder: Path, output_root: Path, preview_scale: float, max_side: int) -> DetectionResult:
    bmps = sorted(folder.glob("*.bmp"))
    if not bmps:
        raise FileNotFoundError(f"No bmp found under {folder}")
    bmp_path = bmps[0]
    mpdat_exists = any(folder.glob("*.mpdat"))
    gray, scale = robust_gray(bmp_path, max_side=max_side)
    method, points = choose_points(gray)
    points_fit, row_col, residual, spacing, rms, max_res, angle, rows, cols, occupancy = fit_grid(points)
    overlay = output_root / "overlays" / f"{folder.name}_{bmp_path.stem}_{method}.png"
    warning = ""
    if len(points_fit) < 12:
        warning = "too_few_points"
    elif np.isfinite(rms) and np.isfinite(spacing) and rms > spacing * 0.35:
        warning = "high_grid_residual"
    draw_overlay(
        bmp_path=bmp_path,
        points=points_fit,
        row_col=row_col,
        scale=scale,
        output_path=overlay,
        preview_scale=preview_scale,
        title=f"{folder.name} {method} n={len(points_fit)} rms={rms:.2f}",
    )
    original_shape = cv2.imread(str(bmp_path), cv2.IMREAD_GRAYSCALE).shape
    return DetectionResult(
        folder=folder.name,
        bmp_name=bmp_path.name,
        mpdat_exists=mpdat_exists,
        image_shape=(int(original_shape[0]), int(original_shape[1])),
        method=method,
        detected_points=int(len(points_fit)),
        estimated_rows=int(rows),
        estimated_cols=int(cols),
        grid_occupancy=float(occupancy),
        spacing_px=float(spacing / scale) if np.isfinite(spacing) else float("nan"),
        grid_rms_px=float(rms / scale) if np.isfinite(rms) else float("nan"),
        grid_max_px=float(max_res / scale) if np.isfinite(max_res) else float("nan"),
        orientation_angle_deg=float(angle),
        overlay_path=str(overlay),
        warning=warning,
    )


def write_results(results: list[DetectionResult], output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    json_path = output_root / "pointboard_detection_summary.json"
    csv_path = output_root / "pointboard_detection_summary.csv"
    payload = [asdict(result) for result in results]
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(payload[0].keys()) if payload else [])
        if payload:
            writer.writeheader()
            writer.writerows(payload)


def main() -> None:
    args = build_parser().parse_args()
    folders = iter_folders(args.input_root, args.sample_names, args.max_samples)
    results: list[DetectionResult] = []
    for folder in folders:
        try:
            result = process_folder(
                folder=folder,
                output_root=args.output_root,
                preview_scale=args.preview_scale,
                max_side=args.max_side,
            )
            results.append(result)
            print(
                f"{result.folder}: method={result.method} points={result.detected_points} "
                f"grid={result.estimated_rows}x{result.estimated_cols} rms={result.grid_rms_px:.2f} "
                f"warning={result.warning}"
            )
        except Exception as exc:
            print(f"{folder.name}: ERROR {exc}")
    write_results(results, args.output_root)


if __name__ == "__main__":
    main()
