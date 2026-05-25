from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    print("Testing robust 2D grid allocation algorithm...")
    
    # 1. Load the scrambled local centers
    local_path = Path("D:/BBNC/Dataset/20251222/raw_calib_assets/mla_centers_local.npy")
    local_centers = np.load(local_path)
    print(f"Loaded local centers of shape: {local_centers.shape}")
    
    # Extract unique valid peak coordinates (y, x)
    valid_mask = ~np.isnan(local_centers[:, :, 0])
    pts = local_centers[valid_mask]  # shape (N, 2) in (y, x) order
    print(f"Extracted {len(pts)} valid peak coordinates")
    
    # 2. Find the seed point closest to the center of the sensor [3500, 4672]
    sensor_center = np.array([3500.0, 4672.0])
    center_idx = np.argmin(np.sum((pts - sensor_center) ** 2, axis=1))
    seed_pt = pts[center_idx]
    print(f"Seed point near center: {seed_pt}")
    
    # 3. Find neighbor in right direction (column vector u) and bottom direction (row vector v)
    # Pitch is roughly 9.0 pixels
    target_u = seed_pt + np.array([0.0, 9.0])
    target_v = seed_pt + np.array([9.0, 0.0])
    
    u_idx = np.argmin(np.sum((pts - target_u) ** 2, axis=1))
    v_idx = np.argmin(np.sum((pts - target_v) ** 2, axis=1))
    
    col_vec = pts[u_idx] - seed_pt  # u vector (y_diff, x_diff)
    row_vec = pts[v_idx] - seed_pt  # v vector (y_diff, x_diff)
    
    print(f"Estimated col basis vector u: {col_vec} (pitch={np.linalg.norm(col_vec):.4f})")
    print(f"Estimated row basis vector v: {row_vec} (pitch={np.linalg.norm(row_vec):.4f})")
    
    # 4. Project all points onto the basis vectors to find initial continuous coordinates
    # We solve: pts - seed_pt = M @ coords => coords = inv(M) @ (pts - seed_pt)
    # M = [row_vec, col_vec] so that row coordinate aligns with row_vec, col coordinate with col_vec
    M = np.column_stack([row_vec, col_vec])  # 2x2 matrix
    inv_M = np.linalg.inv(M)
    
    relative_pts = pts - seed_pt
    coords_cont = (inv_M @ relative_pts.T).T  # shape (N, 2) representing (row, col)
    
    # Round to get initial integer grid indices
    coords_int = np.round(coords_cont).astype(int)
    
    # Offset indices so they are positive (min row = 0, min col = 0)
    min_row = coords_int[:, 0].min()
    min_col = coords_int[:, 1].min()
    coords_int[:, 0] -= min_row
    coords_int[:, 1] -= min_col
    
    nr = coords_int[:, 0].max() + 1
    nc = coords_int[:, 1].max() + 1
    print(f"Initial allocated grid shape: ({nr}, {nc})")
    
    # 5. Fit global affine model to robustly rounded points (where rounding error is < 0.15 index units)
    rounding_error = np.abs(coords_cont - np.round(coords_cont))
    clean_mask = np.all(rounding_error < 0.15, axis=1)
    
    i_clean = coords_int[clean_mask, 0]
    j_clean = coords_int[clean_mask, 1]
    y_clean = pts[clean_mask, 0]
    x_clean = pts[clean_mask, 1]
    
    a_affine = np.column_stack([np.ones_like(i_clean), j_clean, i_clean])
    x_beta = np.linalg.lstsq(a_affine, x_clean, rcond=None)[0]
    y_beta = np.linalg.lstsq(a_affine, y_clean, rcond=None)[0]
    
    print("\nFitted Global Affine Lattice parameters:")
    print(f"  - x_beta: {x_beta}")
    print(f"  - y_beta: {y_beta}")
    
    # 6. Re-assign final grid indices using the fitted global affine model
    # For any point, we solve for its row/col index in the fitted global model:
    # y = y_beta[0] + col * y_beta[1] + row * y_beta[2]
    # x = x_beta[0] + col * x_beta[1] + row * x_beta[2]
    # In matrix form: pts - beta[0] = M_fit @ [col, row]^T
    M_fit = np.array([
        [y_beta[1], y_beta[2]],  # y response to col, row
        [x_beta[1], x_beta[2]]   # x response to col, row
    ])
    inv_M_fit = np.linalg.inv(M_fit)
    
    y0, x0 = y_beta[0], x_beta[0]
    pts_centered = np.column_stack([pts[:, 0] - y0, pts[:, 1] - x0])
    
    final_coords_cont = (inv_M_fit @ pts_centered.T).T  # shape (N, 2) representing (col, row)
    final_coords_int = np.round(final_coords_cont).astype(int)
    
    # final_coords_int is in (col, row) order. Let's convert to (row, col)
    final_rows = final_coords_int[:, 1]
    final_cols = final_coords_int[:, 0]
    
    # Offset so they start at exactly 0
    min_r = final_rows.min()
    min_c = final_cols.min()
    final_rows -= min_r
    final_cols -= min_c
    
    nr_final = final_rows.max() + 1
    nc_final = final_cols.max() + 1
    print(f"Final allocated grid shape: ({nr_final}, {nc_final})")
    
    # Compute residuals
    y_est = y_beta[0] + (final_cols + min_c) * y_beta[1] + (final_rows + min_r) * y_beta[2]
    x_est = x_beta[0] + (final_cols + min_c) * x_beta[1] + (final_rows + min_r) * x_beta[2]
    
    y_diff = pts[:, 0] - y_est
    x_diff = pts[:, 1] - x_est
    dist = np.sqrt(y_diff**2 + x_diff**2)
    
    print("\nRobust Allocation Fit Residuals:")
    print(f"  - Mean residual: {np.mean(dist):.6f} pixels")
    print(f"  - Max residual: {np.max(dist):.6f} pixels")
    print(f"  - 95th percentile: {np.percentile(dist, 95):.6f} pixels")


if __name__ == "__main__":
    main()
