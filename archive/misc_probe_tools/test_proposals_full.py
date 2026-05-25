from __future__ import annotations
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import tifffile as tiff
import time
from scipy.spatial import cKDTree
from algorithms.preprocess.view_sampling import build_lattice_sampling_maps

# =====================================================================
# 1. Soft Parabolic Template
# =====================================================================
def calc_parabolic_template(sz: int, radius: float) -> np.ndarray:
    y, x = np.ogrid[-sz // 2 + 1: sz // 2 + 1, -sz // 2 + 1: sz // 2 + 1]
    dist_sq = x ** 2 + y ** 2
    mask = dist_sq <= radius ** 2
    template = np.zeros((sz, sz), dtype=np.float32)
    template[mask] = 1.0 - dist_sq[mask] / (radius ** 2)
    return template

def detect_peaks_nms(corr: np.ndarray, threshold: float, nms_size: int) -> tuple[np.ndarray, np.ndarray]:
    mask = corr > threshold
    kernel = np.ones((nms_size, nms_size), np.uint8)
    local_max = corr == cv2.dilate(corr, kernel)
    peak_mask = mask & local_max
    return np.where(peak_mask)

# =====================================================================
# 2. Vectorized 2D Paraboloid Peak Fit
# =====================================================================
def fit_paraboloid_peak_vectorized(image: np.ndarray, ry: np.ndarray, rx: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N = len(ry)
    H, W = image.shape
    yy, xx = np.mgrid[-r:r+1, -r:r+1]
    x = xx.flatten()
    y = yy.flatten()
    A = np.column_stack([x**2, y**2, x*y, x, y, np.ones_like(x)])
    A_pinv = np.linalg.pinv(A)
    
    dy, dx = np.mgrid[-r:r+1, -r:r+1]
    y_indices = np.clip(ry[:, None, None] + dy[None, :, :], 0, H - 1)
    x_indices = np.clip(rx[:, None, None] + dx[None, :, :], 0, W - 1)
    
    patches = image[y_indices, x_indices]
    z_all = patches.reshape(N, -1)
    
    coeffs = z_all @ A_pinv.T
    a, b, c, d, e = coeffs[:, 0], coeffs[:, 1], coeffs[:, 2], coeffs[:, 3], coeffs[:, 4]
    denom = 4 * a * b - c**2
    valid = np.abs(denom) > 1e-6
    
    xp = np.zeros(N, dtype=np.float32)
    yp = np.zeros(N, dtype=np.float32)
    xp[valid] = (c[valid] * e[valid] - 2 * b[valid] * d[valid]) / denom[valid]
    yp[valid] = (c[valid] * d[valid] - 2 * a[valid] * e[valid]) / denom[valid]
    
    success = valid & (np.abs(xp) <= r + 1.5) & (np.abs(yp) <= r + 1.5)
    return yp, xp, success

def fit_global_lattice_affine(centers: np.ndarray) -> np.ndarray:
    nr, nc = centers.shape[:2]
    valid_mask = ~np.isnan(centers[:, :, 0])
    i_idx, j_idx = np.where(valid_mask)
    y_valid = centers[i_idx, j_idx, 0]
    x_valid = centers[i_idx, j_idx, 1]

    a_affine = np.vstack([np.ones_like(i_idx), j_idx, i_idx]).T
    x_beta = np.linalg.lstsq(a_affine, x_valid, rcond=None)[0]
    y_beta = np.linalg.lstsq(a_affine, y_valid, rcond=None)[0]
    
    centers_ideal = np.zeros((nr, nc, 2), dtype=np.float32)
    for i in range(nr):
        for j in range(nc):
            centers_ideal[i, j, 0] = y_beta[0] + j * y_beta[1] + i * y_beta[2]
            centers_ideal[i, j, 1] = x_beta[0] + j * x_beta[1] + i * x_beta[2]
    return centers_ideal

def main():
    slope_map_path = r"E:\rawdata\20251203\slope_map.tif"
    centers_ideal_path = r"E:\rawdata\20251203\mla_centers_ideal.npy"
    output_tif_path = r"d:\BBNC\LF_calibration_v2\debug\remapped_views_proposed_cubic.tif"
    
    print(f"Loading slope map: {slope_map_path}")
    image = tiff.imread(slope_map_path).astype(np.float32)
    H, W = image.shape
    
    print(f"Loading reference ideal grid: {centers_ideal_path}")
    ref_grid = np.load(centers_ideal_path)
    nr, nc = ref_grid.shape[:2]
    
    t_start = time.time()
    
    # Extract centers
    template_para = calc_parabolic_template(9, 4.0)
    corr_para = cv2.matchTemplate(image, template_para, cv2.TM_CCOEFF_NORMED)
    py_p, px_p = detect_peaks_nms(corr_para, 0.45, 9)
    offset = 9 // 2
    ry_p = py_p + offset
    rx_p = px_p + offset
    yp_sub, xp_sub, success = fit_paraboloid_peak_vectorized(image, ry_p, rx_p, 3)
    y_sub = ry_p + yp_sub
    x_sub = rx_p + xp_sub
    valid_idx = np.where(success)[0]
    
    valid_mask_ref = ~np.isnan(ref_grid[:, :, 0])
    r_indices, c_indices = np.where(valid_mask_ref)
    ref_coords = np.column_stack([ref_grid[r_indices, c_indices, 0], ref_grid[r_indices, c_indices, 1]])
    kdtree = cKDTree(ref_coords)
    dists, nearest_indices = kdtree.query(np.column_stack([y_sub[valid_idx], x_sub[valid_idx]]))
    match_mask = dists <= 5.0
    matched_points_idx = valid_idx[match_mask]
    grid_indices = nearest_indices[match_mask]
    
    grid_local = np.full((nr, nc, 2), np.nan, dtype=np.float32)
    ri = r_indices[grid_indices]
    ci = c_indices[grid_indices]
    grid_local[ri, ci, 0] = y_sub[matched_points_idx]
    grid_local[ri, ci, 1] = x_sub[matched_points_idx]
    
    centers_new = fit_global_lattice_affine(grid_local)
    
    # 6. Remap 81 Views using cv2.INTER_CUBIC
    print("\nRemapping 81 Sub-aperture Views with INTER_CUBIC...")
    nnum = 9
    viewidxs = np.arange(81)
    v_indices, u_indices = np.unravel_index(viewidxs, (nnum, nnum))
    half_n = nnum // 2
    dvs = (v_indices - half_n).astype(np.float32)
    dus = (u_indices - half_n).astype(np.float32)
    
    maps_x, maps_y = build_lattice_sampling_maps(centers_new, dvs, dus, flip_h=False, flip_w=False)
    
    remapped_views = np.empty((81, nr, nc), dtype=np.float32)
    for i in range(81):
        remapped_views[i] = cv2.remap(
            image,
            maps_x[i],
            maps_y[i],
            interpolation=cv2.INTER_CUBIC, # Change to CUBIC!
            borderMode=cv2.BORDER_REPLICATE,
        )
    
    # Save stack
    tiff.imwrite(output_tif_path, remapped_views, imagej=True, metadata={"axes": "ZYX"})
    print(f"Saved cubic-interpolated stack to: {output_tif_path}")
    
    # 8. Analyze raw slope map periodic fluctuations along a line
    print("\nAnalyzing raw slope map row profile for physical stripe carriers...")
    # Let's take a line in the raw slope map and check for periodicity
    # A line passing through a row of microlenses
    row_idx = int(centers_new[nr // 2, nc // 2, 0])
    line_slice = image[row_idx, 1000:3000]
    
    # Calculate power spectrum (FFT) of this slice to find dominant spatial frequencies
    fft_vals = np.abs(np.fft.rfft(line_slice - np.mean(line_slice)))
    freqs = np.fft.rfftfreq(len(line_slice))
    peak_freq = freqs[np.argmax(fft_vals[5:]) + 5] # Skip low frequency trend
    period_px = 1.0 / peak_freq
    print(f"   Row profile peak FFT period: {period_px:.2f} pixels")
    print(f"   Theoretical MLA column pitch: {np.mean(np.diff(centers_new[nr // 2, :, 1])):.4f} pixels")
    
    print("\n" + "="*55)
    print("Execution Completed Successfully!")
    print("="*55)

if __name__ == '__main__':
    main()
