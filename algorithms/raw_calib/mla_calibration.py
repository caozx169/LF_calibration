from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tifffile as tiff
from loguru import logger
from tqdm import tqdm


TEMPLATE_SIZE = 9
RADIUS = TEMPLATE_SIZE / 2 - 0.5
REFINE_SIZE = 11
REFINE_RADIUS = REFINE_SIZE // 2
CORR_THRESHOLD = 0.5
NMS_SIZE = TEMPLATE_SIZE
ROW_COL_GAP_MIN = 5.0
LATTICE_TOL_RATIO = 0.4



def calc_circ_mask(sz: int, radius: float) -> np.ndarray:
    y, x = np.ogrid[-sz // 2 + 1: sz // 2 + 1, -sz // 2 + 1: sz // 2 + 1]
    return (x ** 2 + y ** 2 <= radius ** 2).astype(np.float32)



def fit_circle_algebraic(patch: np.ndarray) -> tuple[float, float, float, bool]:
    h, w = patch.shape
    smooth = cv2.GaussianBlur(patch.astype(np.float32), (3, 3), 0.8)
    grad_x = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    grad_y = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)

    max_g = grad_mag.max()
    if max_g < 1e-5:
        return 0, 0, 0, False

    mask = grad_mag > (max_g * 0.2)
    yy, xx = np.mgrid[:h, :w]
    ex = xx[mask].astype(np.float64)
    ey = yy[mask].astype(np.float64)
    ew = grad_mag[mask].astype(np.float64)
    if len(ex) < 5:
        return 0, 0, 0, False

    a = np.column_stack([2 * ex, 2 * ey, np.ones(len(ex))])
    b = ex ** 2 + ey ** 2
    w_sqrt = np.sqrt(ew)
    a *= w_sqrt[:, None]
    b *= w_sqrt

    try:
        res, _, _, _ = np.linalg.lstsq(a, b, rcond=None)
    except np.linalg.LinAlgError:
        return 0, 0, 0, False

    cx, cy = res[0], res[1]
    r_sq = res[2] + cx ** 2 + cy ** 2
    if r_sq <= 0:
        return 0, 0, 0, False
    return cx, cy, np.sqrt(r_sq), True



def detect_peaks_nms(corr: np.ndarray, threshold: float, nms_size: int) -> tuple[np.ndarray, np.ndarray]:
    mask = corr > threshold
    kernel = np.ones((nms_size, nms_size), np.uint8)
    local_max = corr == cv2.dilate(corr, kernel)
    peak_mask = mask & local_max
    return np.where(peak_mask)



def process_full_image(image: np.ndarray) -> list[tuple[float, float, float, float, float, bool]]:
    template = calc_circ_mask(TEMPLATE_SIZE, RADIUS)
    corr = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    peak_ys, peak_xs = detect_peaks_nms(corr, CORR_THRESHOLD, NMS_SIZE)
    results = []
    offset = TEMPLATE_SIZE // 2

    for py, px in tqdm(zip(peak_ys, peak_xs), total=len(peak_xs), desc='11x11 circle fitting', ncols=80):
        ry = py + offset
        rx = px + offset
        if ry - REFINE_RADIUS < 0 or ry + REFINE_RADIUS >= image.shape[0] or rx - REFINE_RADIUS < 0 or rx + REFINE_RADIUS >= image.shape[1]:
            continue

        patch = image[ry - REFINE_RADIUS: ry + REFINE_RADIUS + 1, rx - REFINE_RADIUS: rx + REFINE_RADIUS + 1]
        cx_local, cy_local, radius, success = fit_circle_algebraic(patch)
        if success:
            fx = (rx - REFINE_RADIUS) + cx_local
            fy = (ry - REFINE_RADIUS) + cy_local
        else:
            fx, fy, radius = rx, ry, 0.0
        results.append((rx, ry, fx, fy, radius, success))
    return results



def visualize_rois(image: np.ndarray, results: list[tuple[float, float, float, float, float, bool]], output_path: Path) -> None:
    h, w = image.shape
    half_box = 50
    positions = {
        'Center': (h // 2, w // 2),
        'TopLeft': (100, 100),
        'TopRight': (100, w - 100),
        'BottomLeft': (h - 100, 100),
        'BottomRight': (h - 100, w - 100),
    }
    results_np = np.array(results, dtype=float)
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes_flat = axes.ravel()
    disp_overview = cv2.resize(image, (w // 10, h // 10))
    vmin, vmax = np.percentile(disp_overview[disp_overview > 0], [1, 99])
    disp_overview = np.clip((disp_overview - vmin) / (vmax - vmin + 1e-8), 0, 1)
    ax0 = axes_flat[0]
    ax0.imshow(disp_overview, cmap='gray')
    ax0.set_title('Overview')
    ax0.axis('off')

    idx = 1
    for name, (cy, cx) in positions.items():
        ax0.plot(cx // 10, cy // 10, 'rs', markersize=8)
        ax0.annotate(name, (cx // 10, cy // 10), color='red', fontsize=10)
        y1 = max(0, cy - half_box)
        y2 = min(h, cy + half_box)
        x1 = max(0, cx - half_box)
        x2 = min(w, cx + half_box)
        crop = image[y1:y2, x1:x2]
        vmin, vmax = np.percentile(crop, [1, 99])
        disp_crop = np.clip((crop - vmin) / (vmax - vmin + 1e-8), 0, 1)
        ax = axes_flat[idx]
        ax.imshow(disp_crop, cmap='gray', extent=[-0.5, crop.shape[1] - 0.5, crop.shape[0] - 0.5, -0.5])
        mask = (
            (results_np[:, 0] >= x1) & (results_np[:, 0] < x2) &
            (results_np[:, 1] >= y1) & (results_np[:, 1] < y2)
        )
        for rx, ry, fx, fy, radius, success in results_np[mask]:
            rx_l = rx - x1
            ry_l = ry - y1
            fx_l = fx - x1
            fy_l = fy - y1
            ax.plot(rx_l, ry_l, 'b.', markersize=6)
            if success:
                ax.plot(fx_l, fy_l, 'r+', markersize=8, markeredgewidth=1.5)
                ax.add_patch(plt.Circle((fx_l, fy_l), radius, color='cyan', fill=False, linestyle='--', linewidth=1))
                ax.plot([rx_l, fx_l], [ry_l, fy_l], 'g-', alpha=0.4)
        ax.set_xlim(-0.5, crop.shape[1] - 0.5)
        ax.set_ylim(crop.shape[0] - 0.5, -0.5)
        ax.set_title(name)
        ax.axis('off')
        idx += 1
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()



def save_centers_npy(results: list[tuple[float, float, float, float, float, bool]], output_path: Path) -> np.ndarray | None:
    pts = []
    for rx, ry, fx, fy, radius, success in results:
        if success:
            pts.append([fy, fx])
    pts = np.array(pts, dtype=np.float32)
    if len(pts) == 0:
        return None

    y_sorted = np.sort(pts[:, 0])
    y_diffs = np.diff(y_sorted)
    row_pitch = np.median(y_diffs[y_diffs > ROW_COL_GAP_MIN]) if len(y_diffs[y_diffs > ROW_COL_GAP_MIN]) > 0 else 10.0
    x_sorted = np.sort(pts[:, 1])
    x_diffs = np.diff(x_sorted)
    col_pitch = np.median(x_diffs[x_diffs > ROW_COL_GAP_MIN]) if len(x_diffs[x_diffs > ROW_COL_GAP_MIN]) > 0 else 10.0

    pts_y_sorted = pts[np.argsort(pts[:, 0])]
    rows = []
    current_row = [pts_y_sorted[0]]
    current_y_mean = pts_y_sorted[0, 0]
    row_tol = row_pitch * LATTICE_TOL_RATIO
    for pt in pts_y_sorted[1:]:
        if abs(pt[0] - current_y_mean) <= row_tol:
            current_row.append(pt)
            current_y_mean = np.mean([p[0] for p in current_row])
        else:
            rows.append(np.array(current_row))
            current_row = [pt]
            current_y_mean = pt[0]
    if current_row:
        rows.append(np.array(current_row))

    cols_x = []
    current_col_x = [x_sorted[0]]
    col_tol = col_pitch * LATTICE_TOL_RATIO
    for x_val in x_sorted[1:]:
        if abs(x_val - np.mean(current_col_x)) <= col_tol:
            current_col_x.append(x_val)
        else:
            cols_x.append(np.mean(current_col_x))
            current_col_x = [x_val]
    if current_col_x:
        cols_x.append(np.mean(current_col_x))
    cols_x = np.array(cols_x)

    centers = np.full((len(rows), len(cols_x), 2), np.nan, dtype=np.float32)
    for i, row in enumerate(rows):
        for pt in row:
            y, x = pt
            col_idx = np.argmin(np.abs(cols_x - x))
            centers[i, col_idx] = [y, x]

    valid_row_mask = ~np.all(np.isnan(centers[:, :, 0]), axis=1)
    valid_col_mask = ~np.all(np.isnan(centers[:, :, 0]), axis=0)
    if np.any(valid_row_mask) and np.any(valid_col_mask):
        valid_rows_idx = np.where(valid_row_mask)[0]
        valid_cols_idx = np.where(valid_col_mask)[0]
        centers = centers[valid_rows_idx[0]: valid_rows_idx[-1] + 1, valid_cols_idx[0]: valid_cols_idx[-1] + 1, :]

    np.save(output_path, centers)
    return centers



def fit_global_lattice(
    centers: np.ndarray,
    lattice_model: str = 'affine',
) -> tuple[np.ndarray, dict[str, np.ndarray | str]]:
    nr, nc = centers.shape[:2]
    valid_mask = ~np.isnan(centers[:, :, 0])
    i_idx, j_idx = np.where(valid_mask)
    y_valid = centers[i_idx, j_idx, 0]
    x_valid = centers[i_idx, j_idx, 1]

    if lattice_model not in {'rect', 'affine'}:
        raise ValueError("lattice_model must be either 'rect' or 'affine'")

    centers_ideal = np.zeros((nr, nc, 2), dtype=np.float32)
    if lattice_model == 'rect':
        a_x = np.vstack([np.ones_like(j_idx), j_idx]).T
        x_beta = np.linalg.lstsq(a_x, x_valid, rcond=None)[0]
        a_y = np.vstack([np.ones_like(i_idx), i_idx]).T
        y_beta = np.linalg.lstsq(a_y, y_valid, rcond=None)[0]
        for i in range(nr):
            for j in range(nc):
                centers_ideal[i, j, 0] = y_beta[0] + i * y_beta[1]
                centers_ideal[i, j, 1] = x_beta[0] + j * x_beta[1]
        params = {
            'model': lattice_model,
            'x_beta': np.asarray([x_beta[0], x_beta[1], 0.0], dtype=np.float32),
            'y_beta': np.asarray([y_beta[0], 0.0, y_beta[1]], dtype=np.float32),
        }
        return centers_ideal, params

    a_affine = np.vstack([np.ones_like(i_idx), j_idx, i_idx]).T
    x_beta = np.linalg.lstsq(a_affine, x_valid, rcond=None)[0]
    y_beta = np.linalg.lstsq(a_affine, y_valid, rcond=None)[0]
    for i in range(nr):
        for j in range(nc):
            centers_ideal[i, j, 0] = y_beta[0] + j * y_beta[1] + i * y_beta[2]
            centers_ideal[i, j, 1] = x_beta[0] + j * x_beta[1] + i * x_beta[2]
    params = {
        'model': lattice_model,
        'x_beta': np.asarray(x_beta, dtype=np.float32),
        'y_beta': np.asarray(y_beta, dtype=np.float32),
    }
    return centers_ideal, params



def _normalized_background_image(slope_map: np.ndarray) -> np.ndarray:
    positive = slope_map[slope_map > 0]
    if positive.size == 0:
        return np.zeros_like(slope_map, dtype=np.uint8)
    vmin, vmax = np.percentile(positive, [1, 99])
    normalized = np.clip((slope_map - vmin) / (vmax - vmin + 1e-8), 0, 1)
    return (normalized * 255.0).astype(np.uint8)



def _plot_grid_overlay(
    slope_map: np.ndarray,
    centers: np.ndarray,
    output_path: Path,
    *,
    line_color: tuple[int, int, int],
    point_color: tuple[int, int, int],
    point_radius: int,
    line_thickness: int = 1,
) -> None:
    background = _normalized_background_image(slope_map)
    canvas = cv2.cvtColor(background, cv2.COLOR_GRAY2BGR)
    valid_mask = ~np.isnan(centers[:, :, 0])
    nr, nc = centers.shape[:2]

    for i in range(nr):
        for j in range(nc):
            if not valid_mask[i, j]:
                continue
            y1, x1 = centers[i, j]
            p1 = (int(round(x1)), int(round(y1)))
            if j + 1 < nc and valid_mask[i, j + 1]:
                y2, x2 = centers[i, j + 1]
                p2 = (int(round(x2)), int(round(y2)))
                cv2.line(canvas, p1, p2, line_color, thickness=line_thickness, lineType=cv2.LINE_AA)
            if i + 1 < nr and valid_mask[i + 1, j]:
                y2, x2 = centers[i + 1, j]
                p2 = (int(round(x2)), int(round(y2)))
                cv2.line(canvas, p1, p2, line_color, thickness=line_thickness, lineType=cv2.LINE_AA)
            cv2.circle(canvas, p1, point_radius, point_color, thickness=-1, lineType=cv2.LINE_AA)

    cv2.imwrite(str(output_path), canvas)



def visualize_centers_grid(slope_map: np.ndarray, centers: np.ndarray, output_path: Path) -> None:
    _plot_grid_overlay(
        slope_map,
        centers,
        output_path,
        line_color=(255, 0, 0),
        point_color=(0, 0, 255),
        point_radius=1,
    )



def visualize_ideal_lattice_grid(slope_map: np.ndarray, centers_ideal: np.ndarray, output_path: Path) -> None:
    _plot_grid_overlay(
        slope_map,
        centers_ideal,
        output_path,
        line_color=(0, 200, 100),
        point_color=(0, 212, 255),
        point_radius=1,
    )



def run(
    slope_map_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    template_size: int = 9,
    radius: float | None = None,
    refine_size: int = 11,
    corr_threshold: float = 0.5,
    nms_size: int | None = None,
    row_col_gap_min: float = 5.0,
    lattice_tol_ratio: float = 0.4,
    lattice_model: str = 'affine',
) -> dict[str, Path]:
    global TEMPLATE_SIZE, RADIUS, REFINE_SIZE, REFINE_RADIUS, CORR_THRESHOLD, NMS_SIZE, ROW_COL_GAP_MIN, LATTICE_TOL_RATIO

    slope_map_path = Path(slope_map_path)
    output_dir = Path(output_dir) if output_dir is not None else slope_map_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    TEMPLATE_SIZE = int(template_size)
    if TEMPLATE_SIZE <= 0:
        raise ValueError('template_size must be positive')
    if TEMPLATE_SIZE % 2 == 0:
        raise ValueError('template_size must be odd')
    RADIUS = float(radius if radius is not None else (TEMPLATE_SIZE / 2 - 0.5))
    REFINE_SIZE = int(refine_size)
    if REFINE_SIZE <= 0 or REFINE_SIZE % 2 == 0:
        raise ValueError('refine_size must be a positive odd integer')
    REFINE_RADIUS = REFINE_SIZE // 2
    CORR_THRESHOLD = float(corr_threshold)
    NMS_SIZE = int(nms_size if nms_size is not None else TEMPLATE_SIZE)
    if NMS_SIZE <= 0:
        raise ValueError('nms_size must be positive')
    ROW_COL_GAP_MIN = float(row_col_gap_min)
    LATTICE_TOL_RATIO = float(lattice_tol_ratio)

    image = tiff.imread(slope_map_path).astype(np.float32)
    logger.info(f'Loading slope map for MLA calibration: {slope_map_path}')
    results = process_full_image(image)
    logger.info(f'MLA circle fitting complete: {len(results)} candidate centers')
    local_path = output_dir / 'mla_centers_local.npy'
    logger.info(f'Building local MLA center grid: {local_path}')
    centers_local = save_centers_npy(results, local_path)
    logger.info('Saving MLA ROI fit check image')
    visualize_rois(image, results, output_dir / 'roi_fit_check.png')
    outputs = {'mla_centers_local': local_path}
    if centers_local is None:
        raise RuntimeError('No valid MLA centers were detected.')

    logger.info(f'Saving detected MLA center grid overlay: shape={centers_local.shape}')
    visualize_centers_grid(image, centers_local, output_dir / 'mla_centers_check.png')
    logger.info(f'Fitting global MLA lattice: model={lattice_model}')
    centers_ideal, _ = fit_global_lattice(centers_local, lattice_model=lattice_model)
    centers_ideal_path = output_dir / 'mla_centers_ideal.npy'
    logger.info(f'Writing ideal MLA centers: {centers_ideal_path}, shape={centers_ideal.shape}')
    np.save(centers_ideal_path, centers_ideal)
    logger.info('Saving ideal MLA lattice overlay')
    visualize_ideal_lattice_grid(image, centers_ideal, output_dir / 'mla_ideal_check.png')
    outputs['mla_centers_ideal'] = centers_ideal_path
    return outputs



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument('--slope-map-path', required=True)
    parser.add_argument('--output-dir')
    parser.add_argument('--template-size', type=int, default=9)
    parser.add_argument('--radius', type=float)
    parser.add_argument('--refine-size', type=int, default=11)
    parser.add_argument('--corr-threshold', type=float, default=0.5)
    parser.add_argument('--nms-size', type=int)
    parser.add_argument('--row-col-gap-min', type=float, default=5.0)
    parser.add_argument('--lattice-tol-ratio', type=float, default=0.4)
    parser.add_argument('--lattice-model', choices=['rect', 'affine'], default='affine')
    return parser



def main() -> None:
    args = build_parser().parse_args()
    run(
        args.slope_map_path,
        args.output_dir,
        template_size=args.template_size,
        radius=args.radius,
        refine_size=args.refine_size,
        corr_threshold=args.corr_threshold,
        nms_size=args.nms_size,
        row_col_gap_min=args.row_col_gap_min,
        lattice_tol_ratio=args.lattice_tol_ratio,
        lattice_model=args.lattice_model,
    )


if __name__ == '__main__':
    main()

