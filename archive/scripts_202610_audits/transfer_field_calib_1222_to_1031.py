"""Transfer 1222 field calibration assets to 1031 coordinate system.

The two datasets share the same optical system (GMAX3265 + 105mm F/2.8) but differ
in flip convention: 1031 has flip_w=False, 1222 has flip_w=True.

The transfer requires three coordinate transforms:
  1. Mirror the block grid along the X axis (horizontal)
  2. Permute view indices: view(dv, du) -> view(dv, -du)  [u is along image width]
  3. Negate the dx component of fieldoffset

The a/b/c model coefficients are spatially remapped with the blocks.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat


def build_view_mirror_map(uv_offsets: np.ndarray) -> np.ndarray:
    """Build a permutation array that maps each view to its u-mirror counterpart.

    uv_offsets is (N, 2) with columns (dv, du) per the 'vu' ordering convention.
    Under flip_w, view (dv, du) maps to view (dv, -du).
    """
    n = len(uv_offsets)
    perm = np.arange(n)
    for i in range(n):
        dv, du = uv_offsets[i]
        target = np.where((uv_offsets[:, 0] == dv) & (uv_offsets[:, 1] == -du))[0]
        if len(target) == 1:
            perm[i] = target[0]
        else:
            raise ValueError(f"No unique mirror for view {i} at (dv={dv}, du={du})")
    return perm


def transfer_field_calibration(src_mat_path: str, dst_mat_path: str) -> None:
    """Read src field_calibration.mat (1222), apply flip_w transform, save to dst."""
    mat = loadmat(src_mat_path)

    # Extract key arrays
    a = np.asarray(mat['a'])            # (numBlocksX, numBlocksY)
    b = np.asarray(mat['b'])
    c = np.asarray(mat['c'])
    fo = np.asarray(mat['fieldoffset'])  # (numBlocksX, numBlocksY, numViews, 2)
    uv_offsets = np.asarray(mat['uv_offsets']).reshape(-1, 2)  # (N, 2), order='vu'

    num_bx = a.shape[0]

    # 1) Build view mirror permutation
    view_perm = build_view_mirror_map(uv_offsets)

    # 2) Mirror block grid along X axis (axis 0 = blockX)
    a_new = a[::-1, :].copy()
    b_new = b[::-1, :].copy()
    c_new = c[::-1, :].copy()
    fo_new = fo[::-1, :, :, :].copy()

    # 3) Permute views according to u-mirror
    fo_new = fo_new[:, :, view_perm, :]

    # 4) Negate dx component (axis -1, index 0 = 'x' per offset_component_order='xy')
    fo_new[:, :, :, 0] = -fo_new[:, :, :, 0]

    # Also remap block-level diagnostic arrays if present
    remap_keys_2d = [
        'block_sample_count', 'block_initial_fit_sample_count',
        'block_fit_sample_count', 'block_residual_reject_count',
        'block_residual_reject_ratio', 'block_residual_reject_applied',
        'block_fallback_mask', 'block_residual_rms',
    ]
    remap_keys_3d = [
        'block_depth_bin_count_before', 'block_depth_bin_count_after',
    ]

    # Build output dict - copy everything, override transformed fields
    out = {}
    for key in mat:
        if key.startswith('__'):
            continue
        out[key] = mat[key]

    out['a'] = a_new
    out['b'] = b_new
    out['c'] = c_new
    out['fieldoffset'] = fo_new

    for key in remap_keys_2d:
        if key in mat:
            out[key] = np.asarray(mat[key])[::-1, :].copy()
    for key in remap_keys_3d:
        if key in mat:
            out[key] = np.asarray(mat[key])[::-1, :, :].copy()

    # Also remap block_centers_xy - mirror the X coordinate
    if 'block_centers_xy' in mat:
        bc = np.asarray(mat['block_centers_xy']).copy()  # (bx, by, 2)
        image_size = np.asarray(mat['image_size']).flatten()  # [H, W]
        W = image_size[1]
        bc_new = bc[::-1, :, :].copy()
        bc_new[:, :, 0] = W - 1 - bc_new[:, :, 0]  # mirror x coordinate
        out['block_centers_xy'] = bc_new

    # Save
    savemat(dst_mat_path, out)
    print(f"Saved transferred field calibration to {dst_mat_path}")

    # Also create a transferred coef.mat
    # coef.a = -model_a(centerx, centery), coef.c = -model_c(centerx, centery)
    centerx = round(num_bx / 2) - 1  # 0-indexed
    centery = a_new.shape[1] // 2
    coef = {
        'a': float(-a_new[centerx, centery]),
        'b': float(b_new[centerx, centery]),
        'c': float(-c_new[centerx, centery]),
    }
    coef_path = str(Path(dst_mat_path).parent / 'coef.mat')
    savemat(coef_path, coef)
    print(f"Saved transferred coef to {coef_path}")

    # Print comparison summary
    print(f"\nSource a (center): {float(a[centerx, centery]):.4f}")
    print(f"Target a (center): {float(a_new[centerx, centery]):.4f}")
    print(f"Source c (center): {float(c[centerx, centery]):.6f}")
    print(f"Target c (center): {float(c_new[centerx, centery]):.6f}")


if __name__ == '__main__':
    src = r"D:\BBNC\Dataset\20251222\field_calib_assets\field_calibration.mat"
    # Save to a separate directory to avoid overwriting the fresh 1031 calibration
    dst_dir = Path(r"D:\BBNC\Dataset\20251031\noscan3\field_calib_assets_from_1222")
    dst_dir.mkdir(exist_ok=True)
    dst = str(dst_dir / "field_calibration.mat")

    transfer_field_calibration(src, dst)
    print(f"\nTransferred assets saved to: {dst_dir}")
    print("To test: swap the field_calib_assets symlink or update config to point here.")
