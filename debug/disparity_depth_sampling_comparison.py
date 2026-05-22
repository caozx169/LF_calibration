from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tifffile as tif

# Set up matplotlib to save high-quality PNGs
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]  # Support Chinese labels
plt.rcParams["axes.unicode_minus"] = False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare disparity-depth scatter plot using Round vs Bilinear depth sampling."
    )
    parser.add_argument(
        "--stack",
        type=Path,
        default=Path(r"D:\BBNC\Dataset\20251222\checkboard_remap\00002.tif"),
        help="Input 81-view checkerboard tif stack.",
    )
    parser.add_argument(
        "--depth",
        type=Path,
        default=Path(r"D:\BBNC\Dataset\20251222\checkboard_remap\00002_z_proj.tif"),
        help="Input projected depth map.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(r"D:\BBNC\Dataset\20251222\checkboard_remap"),
        help="Input dataset directory containing all stack .tif files.",
    )
    parser.add_argument(
        "--num-stacks",
        type=int,
        default=8,
        help="Number of stacks to sample across the depth range.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(r"debug\disparity_depth_comparison"),
        help="Output directory to save plots.",
    )
    parser.add_argument(
        "--campose-mat",
        type=Path,
        default=Path(r"D:\BBNC\Dataset\20251222\center_calib_assets\iniCamPose.mat"),
        help="Path to iniCamPose.mat containing camera intrinsics.",
    )
    parser.add_argument(
        "--square-size",
        type=float,
        default=20.0,
        help="Physical square size of the checkerboard in mm.",
    )
    parser.add_argument(
        "--match-radius",
        type=float,
        default=12.0,
        help="Proximity threshold for matching corners.",
    )
    parser.add_argument(
        "--nnum",
        type=int,
        default=9,
        help="Angular resolution (grid size, e.g. 9 for 9x9 grid).",
    )
    parser.add_argument(
        "--view-scope",
        choices=["center5x5", "all"],
        default="center5x5",
        help="Views used for disparity scatter. Production 20251222 field calibration uses center5x5.",
    )
    parser.add_argument(
        "--include-pnp",
        action="store_true",
        help="Also plot a SolvePnP-derived depth reference. Round vs bilinear projected depth is always computed.",
    )
    return parser


def load_camera_intrinsics(mat_path: Path) -> np.ndarray:
    """Load camera matrix K from iniCamPose.mat, or return a high-quality fallback matrix."""
    if mat_path.exists():
        try:
            from scipy.io import loadmat
            mat = loadmat(mat_path)
            if 'K' in mat:
                print(f"Successfully loaded K from {mat_path.name}")
                return mat['K'].astype(np.float64)
        except Exception as e:
            print(f"Warning: Failed to load {mat_path.name}: {e}")
    
    print("Warning: iniCamPose.mat not found or failed to load. Using standard fallback calibration matrix.")
    # Standard fallback camera matrix K
    K = np.array([
        [4090.08681, 0.0, 473.027465],
        [0.0, 4091.73150, 425.647505],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)
    return K


def estimate_depth_pnp(corners: np.ndarray, pattern_size: tuple[int, int], square_size: float, K: np.ndarray) -> np.ndarray:
    """
    Solve-PnP camera pose estimation to compute geometric depth for each chessboard corner.
    """
    cols, rows = pattern_size
    # Define 3D object coordinates in row-major order (matching findChessboardCornersSB)
    obj_pts = np.zeros((rows * cols, 3), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            obj_pts[r * cols + c] = [c * square_size, r * square_size, 0.0]
            
    # Run iterative PnP
    ok, rvec, tvec = cv2.solvePnP(
        obj_pts, 
        corners, 
        K, 
        distCoeffs=None, 
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        print("Warning: solvePnP failed. Returning NaNs.")
        return np.full((len(corners),), np.nan, dtype=np.float32)
        
    R, _ = cv2.Rodrigues(rvec)
    
    # Calculate Z coordinate (depth) in camera coordinates for each corner
    depths = np.zeros(len(corners), dtype=np.float32)
    for i in range(len(corners)):
        x_obj, y_obj, _ = obj_pts[i]
        depths[i] = R[2, 0] * x_obj + R[2, 1] * y_obj + tvec[2, 0]
        
    return depths




def to_uint8_image(view: np.ndarray) -> np.ndarray:
    if view.dtype == np.uint8:
        return view
    arr = view.astype(np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    lo, hi = np.percentile(finite, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((arr - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def detect_corners(gray: np.ndarray, pattern_size: tuple[int, int] | None = None) -> tuple[np.ndarray, tuple[int, int]] | tuple[None, None]:
    """Detect checkerboard corners. Returns (corners_xy, pattern_size) or (None, None)."""
    if pattern_size is not None:
        sizes = [pattern_size]
    else:
        preferred = [(11, 8), (10, 7), (9, 6), (8, 6), (7, 6), (12, 8), (13, 9)]
        broad = [(c, r) for c in range(4, 15) for r in range(4, 11)]
        sizes = []
        seen = set()
        for size in preferred + broad:
            if size not in seen:
                sizes.append(size)
                seen.add(size)

    flags_sb = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    
    for size in sizes:
        ok, corners = cv2.findChessboardCornersSB(gray, size, flags=flags_sb)
        if not ok:
            ok, corners = cv2.findChessboardCorners(gray, size, flags=flags)
            if ok:
                corners = cv2.cornerSubPix(
                    gray, corners, (7, 7), (-1, -1),
                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001),
                )
        if ok and corners is not None:
            return corners.reshape(-1, 2).astype(np.float32), size
    return None, None


def match_points(reference: np.ndarray, target: np.ndarray, radius: float) -> np.ndarray:
    matches = np.full((len(reference), 2), np.nan, dtype=np.float32)
    if len(reference) == 0 or len(target) == 0:
        return matches
    shift = np.median(target, axis=0) - np.median(reference, axis=0)
    predicted = reference + shift[None, :]
    used = set()
    for idx, point in enumerate(predicted):
        deltas = target - point[None, :]
        dists = np.sqrt(np.sum(deltas * deltas, axis=1))
        order = np.argsort(dists)
        for candidate in order:
            if float(dists[candidate]) > radius:
                break
            if int(candidate) in used:
                continue
            matches[idx] = target[candidate]
            used.add(int(candidate))
            break
    return matches


def selected_view_indices(nnum: int, scope: str) -> np.ndarray:
    if scope == "all":
        return np.arange(nnum * nnum, dtype=np.int32)
    if scope == "center5x5":
        center = nnum // 2
        radius = 2
        return np.asarray(
            [
                row * nnum + col
                for row in range(center - radius, center + radius + 1)
                for col in range(center - radius, center + radius + 1)
            ],
            dtype=np.int32,
        )
    raise ValueError(f"Unsupported view scope: {scope}")


def compute_uv_offsets(view_indices: np.ndarray, nnum: int) -> tuple[np.ndarray, int]:
    uvs = np.asarray([divmod(int(idx), nnum) for idx in view_indices], dtype=np.float32)
    center_uv = np.asarray([nnum // 2, nnum // 2], dtype=np.float32)
    uv_offsets = uvs - center_uv[None, :]
    center_local = np.where(np.all(uv_offsets == 0, axis=1))[0]
    if center_local.size != 1:
        raise ValueError(f"Selected views must contain exactly one center view, got {center_local.size}")
    return uv_offsets, int(center_local[0])


def compute_norm_disparity(
    tracks: np.ndarray,
    center_local_idx: int,
    uv_offsets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute normalized disparity exactly as production does.
    
    norm_disp = (dx * du_dir + dy * dv_dir) / uv_norm
    """
    non_center = np.where(np.any(uv_offsets != 0, axis=1))[0]
    values = []
    point_ids = []
    view_ids = []
    center = tracks[:, center_local_idx, :]
    for local_idx in non_center:
        uv = uv_offsets[local_idx].astype(np.float32)
        uv_norm = float(np.linalg.norm(uv))
        if uv_norm <= 0:
            continue
        uv_dir = uv / uv_norm
        
        # disp: shape (N_corners, 2), where disp[:, 0] is dx, disp[:, 1] is dy
        disp = tracks[:, local_idx, :] - center
        valid = np.all(np.isfinite(disp), axis=1) & np.all(np.isfinite(center), axis=1)
        
        # uv_offsets contains [dv, du], so uv_dir[0] is dv_dir, uv_dir[1] is du_dir
        norm_disp = (disp[:, 0] * uv_dir[1] + disp[:, 1] * uv_dir[0]) / uv_norm
        values.append(norm_disp[valid])
        point_ids.append(np.where(valid)[0].astype(np.int32))
        view_ids.append(np.full((int(np.sum(valid)),), local_idx, dtype=np.int32))
        
    if not values:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32)
    return (
        np.concatenate(values).astype(np.float32),
        np.concatenate(point_ids).astype(np.int32),
        np.concatenate(view_ids).astype(np.int32),
    )


# ── Baseline depth sampling (ROUND) ──
def sample_depth_round(depth: np.ndarray, points: np.ndarray) -> np.ndarray:
    values = np.full((len(points),), np.nan, dtype=np.float32)
    height, width = depth.shape
    for idx, (x, y) in enumerate(points):
        xi = int(round(float(x)))
        yi = int(round(float(y)))
        if 0 <= xi < width and 0 <= yi < height:
            values[idx] = float(depth[yi, xi])
    return values


# ── Improved depth sampling (BILINEAR) ──
def sample_depth_bilinear(depth: np.ndarray, points: np.ndarray) -> np.ndarray:
    values = np.full((len(points),), np.nan, dtype=np.float32)
    height, width = depth.shape
    for idx, (x, y) in enumerate(points):
        xf = float(x)
        yf = float(y)
        if 0 <= xf < width - 1 and 0 <= yf < height - 1:
            x0 = int(np.floor(xf))
            x1 = x0 + 1
            y0 = int(np.floor(yf))
            y1 = y0 + 1
            
            wx = xf - x0
            wy = yf - y0
            
            v00 = depth[y0, x0]
            v01 = depth[y0, x1]
            v10 = depth[y1, x0]
            v11 = depth[y1, x1]
            
            if np.all(np.isfinite([v00, v01, v10, v11])):
                values[idx] = (
                    (1.0 - wx) * (1.0 - wy) * v00 +
                    wx * (1.0 - wy) * v01 +
                    (1.0 - wx) * wy * v10 +
                    wx * wy * v11
                )
    return values


def reciprocal_model(z: np.ndarray, a: float, c: float) -> np.ndarray:
    """Disparity vs Depth reciprocal model (with parameter b locked to 0)"""
    return a / z + c


def fit_and_evaluate(depths: np.ndarray, disparities: np.ndarray) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """Fit reciprocal model and compute RMS error of the fit analytically."""
    mask = np.isfinite(depths) & np.isfinite(disparities) & (depths > 0)
    zs = depths[mask].astype(np.float64)
    ds = disparities[mask].astype(np.float64)
    
    if len(zs) < 2:
        return 0.0, 0.0, 0.0, np.array([]), np.array([])
        
    # Since d = a/z + c, we can fit a linear model d = a * (1/z) + c using np.polyfit
    inv_z = 1.0 / zs
    popt = np.polyfit(inv_z, ds, 1)
    a_fit, c_fit = popt
    
    preds = reciprocal_model(zs, a_fit, c_fit)
    residuals = ds - preds
    rmse = np.sqrt(np.mean(residuals ** 2))
    
    # Sort for plotting smooth curve
    sort_idx = np.argsort(zs)
    zs_sorted = zs[sort_idx]
    preds_sorted = preds[sort_idx]
    return float(a_fit), float(c_fit), rmse, zs_sorted, preds_sorted



def main() -> None:
    try:
        args = build_parser().parse_args()
        
        # Load camera intrinsics
        K = load_camera_intrinsics(args.campose_mat)
        
        # ── Determine stacks to process ──
        stacks_to_process: list[tuple[Path, Path]] = []
        
        if args.dataset_dir.exists():
            all_stacks = sorted([
                f for f in args.dataset_dir.glob("*.tif") 
                if not any(x in f.name for x in ["_x", "_y", "_z", "_proj"])
            ])
            if len(all_stacks) > 0:
                # Sample evenly across depth range
                indices = np.linspace(0, len(all_stacks) - 1, min(args.num_stacks, len(all_stacks)), dtype=int)
                for idx in indices:
                    stack_path = all_stacks[idx]
                    depth_path = args.dataset_dir / f"{stack_path.stem}_z_proj.tif"
                    if depth_path.exists():
                        stacks_to_process.append((stack_path, depth_path))
                    else:
                        print(f"Warning: Depth map {depth_path.name} not found for stack {stack_path.name}, skipping.")
            else:
                print(f"No stack tif files found in {args.dataset_dir}. Falling back to single stack mode.")
        else:
            print(f"Dataset directory {args.dataset_dir} does not exist. Falling back to single stack mode.")
            
        if not stacks_to_process:
            if not args.stack.exists():
                print(f"Error: Stack file not found at: {args.stack}")
                sys.exit(1)
            if not args.depth.exists():
                print(f"Error: Depth file not found at: {args.depth}")
                sys.exit(1)
            stacks_to_process.append((args.stack, args.depth))
            
        print(f"\nProcessing {len(stacks_to_process)} stacks to aggregate disparity-depth data:")
        for s_path, d_path in stacks_to_process:
            print(f"  - Stack: {s_path.name} | Depth Map: {d_path.name}")
            
        all_round_zs, all_round_ds = [], []
        all_b_zs, all_b_ds = [], []
        all_pnp_zs, all_pnp_ds = [], []
        pattern_size = None
        nnum = args.nnum
        view_indices = selected_view_indices(nnum, args.view_scope)
        uv_offsets, center_local_idx = compute_uv_offsets(view_indices, nnum)
        center_view_idx = int(view_indices[center_local_idx])
        print(f"View scope: {args.view_scope}, selected {len(view_indices)} views, center view index: {center_view_idx}")
        
        for s_path, d_path in stacks_to_process:
            print(f"\n--- Processing {s_path.name} ---")
            stack = tif.imread(s_path)
            depth_map = tif.imread(d_path).astype(np.float32)
            
            n_views = stack.shape[0]
            assert n_views == nnum * nnum, f"Stack contains {n_views} views, but grid size is set to {nnum}x{nnum}"
            
            # Corner detection only in the selected view scope.
            detected_corners: dict[int, np.ndarray] = {}
            for local_idx, view_idx in enumerate(view_indices):
                gray = to_uint8_image(stack[int(view_idx)])
                corners, pat = detect_corners(gray, pattern_size)
                if corners is not None:
                    detected_corners[local_idx] = corners
                    if pattern_size is None:
                        pattern_size = pat
                        print(f"Detected checkerboard pattern size: {pattern_size}")
                        
            if not detected_corners:
                print(f"Warning: Could not detect checkerboard in any view for stack {s_path.name}, skipping.")
                continue
                
            center_corners = detected_corners.get(center_local_idx)
            if center_corners is None:
                print(f"Warning: Chessboard not detected in the center view for stack {s_path.name}, skipping.")
                continue
                
            print(f"Chessboard detected in {len(detected_corners)}/{len(view_indices)} selected views.")
            
            # Align / Track corners
            tracks = np.full((len(center_corners), len(view_indices), 2), np.nan, dtype=np.float32)
            tracks[:, center_local_idx, :] = center_corners
            for local_idx in range(len(view_indices)):
                if local_idx == center_local_idx:
                    continue
                if local_idx in detected_corners:
                    corners = detected_corners[local_idx]
                    if len(corners) == len(center_corners):
                        # Resolve 180-degree flip exactly like MATLAB detectCheckerboardPoints
                        dist_normal = np.max(np.abs(corners - center_corners))
                        dist_flipped = np.max(np.abs(corners[::-1] - center_corners))
                        if dist_flipped < dist_normal:
                            corners = corners[::-1]
                        tracks[:, local_idx, :] = corners
            
            # Calculate the same normalized disparity projection used by production,
            # but only for the selected diagnostic view scope.
            norm_disp, point_ids, _view_ids = compute_norm_disparity(tracks, center_local_idx, uv_offsets)
            
            # Sample projected depths at center-view corner coordinates.
            depths_round = sample_depth_round(depth_map, center_corners)
            depths_bilinear = sample_depth_bilinear(depth_map, center_corners)
            
            depths_pnp = None
            if args.include_pnp:
                depths_pnp = estimate_depth_pnp(center_corners, pattern_size, square_size=args.square_size, K=K)
                # Align PnP scale for visualization only. Projected depth remains the reference.
                valid_both = np.isfinite(depths_bilinear) & np.isfinite(depths_pnp) & (depths_bilinear > 0) & (depths_pnp > 0)
                if np.any(valid_both):
                    scale_factor = np.mean(depths_bilinear[valid_both]) / np.mean(depths_pnp[valid_both])
                    depths_pnp *= scale_factor
                
            # Replicate depths for each disparity pair
            disp_depths_round = depths_round[point_ids]
            disp_depths_bilinear = depths_bilinear[point_ids]
            disp_depths_pnp = depths_pnp[point_ids] if depths_pnp is not None else None
            
            # Filter valid pairs
            mask_r = np.isfinite(disp_depths_round) & np.isfinite(norm_disp) & (disp_depths_round > 0)
            mask_b = np.isfinite(disp_depths_bilinear) & np.isfinite(norm_disp) & (disp_depths_bilinear > 0)
            all_round_zs.append(disp_depths_round[mask_r])
            all_round_ds.append(norm_disp[mask_r])
            
            all_b_zs.append(disp_depths_bilinear[mask_b])
            all_b_ds.append(norm_disp[mask_b])
            if disp_depths_pnp is not None:
                mask_pnp = np.isfinite(disp_depths_pnp) & np.isfinite(norm_disp) & (disp_depths_pnp > 0)
                all_pnp_zs.append(disp_depths_pnp[mask_pnp])
                all_pnp_ds.append(norm_disp[mask_pnp])
            
        if not all_b_zs:
            print("Error: No valid disparity-depth pairs could be extracted from any of the stacks.")
            sys.exit(1)
            
        round_zs = np.concatenate(all_round_zs)
        round_ds = np.concatenate(all_round_ds)
        b_zs = np.concatenate(all_b_zs)
        b_ds = np.concatenate(all_b_ds)
        pnp_zs = np.concatenate(all_pnp_zs) if all_pnp_zs else np.zeros((0,), dtype=np.float32)
        pnp_ds = np.concatenate(all_pnp_ds) if all_pnp_ds else np.zeros((0,), dtype=np.float32)
        
        print(f"\n=== Aggregated Results from {len(stacks_to_process)} Stacks ===")
        print(f"Total fitting pairs (Round Projected): {len(round_zs)}")
        print(f"Total fitting pairs (Bilinear Projected): {len(b_zs)}")
        if args.include_pnp:
            print(f"Total fitting pairs (Solve-PnP Geometry): {len(pnp_zs)}")
        
        # ── Fit Reciprocal Model and evaluate RMSE ──
        print("\n=== Fitting Disparity-Depth Relationship Curve ===")
        a_r, c_r, rmse_r, sorted_rz, sorted_rpred = fit_and_evaluate(round_zs, round_ds)
        a_b, c_b, rmse_b, sorted_bz, sorted_bpred = fit_and_evaluate(b_zs, b_ds)
        pnp_fit = fit_and_evaluate(pnp_zs, pnp_ds) if args.include_pnp else None
        
        print(f"ROUND Projected:     a={a_r:.4f}, c={c_r:.4f}, RMSE={rmse_r:.6f} pixels")
        print(f"BILINEAR Projected:  a={a_b:.4f}, c={c_b:.4f}, RMSE={rmse_b:.6f} pixels")
        if rmse_r > 0:
            improvement = (rmse_r - rmse_b) / rmse_r * 100.0
            print(f"Bilinear vs Round RMSE change: {improvement:+.4f}%")
        if pnp_fit is not None:
            a_pnp, c_pnp, rmse_pnp, sorted_pnpz, sorted_pnppred = pnp_fit
            print(f"SOLVE-PNP Geometry:  a={a_pnp:.4f}, c={c_pnp:.4f}, RMSE={rmse_pnp:.6f} pixels")
        
        # ── Plotting Comparison ──
        args.output_dir.mkdir(parents=True, exist_ok=True)
        plot_path = args.output_dir / "disparity_depth_comparison.png"
        
        ncols = 3 if args.include_pnp else 2
        fig, axes = plt.subplots(1, ncols, figsize=(7.2 * ncols, 6.5), dpi=140)
        axes = np.atleast_1d(axes)
        
        # Subplot 1: Round projected depth
        ax0 = axes[0]
        ax0.scatter(round_zs, round_ds, s=3, alpha=0.15, color="darkorange", label="Data points")
        ax0.plot(sorted_rz, sorted_rpred, color="black", linewidth=2.0, label=f"Fit: d = {a_r:.1f}/z + {c_r:.3f}")
        ax0.set_xlabel("Depth (z) / mm", fontsize=10)
        ax0.set_ylabel("Normalized Disparity", fontsize=10)
        ax0.set_title(f"Projected Depth Map (Round)\nRMSE = {rmse_r:.5f} px", fontsize=12, fontweight="bold")
        ax0.grid(True, alpha=0.2)
        ax0.legend(loc="upper right")

        # Subplot 2: Bilinear projected depth
        ax1 = axes[1]
        ax1.scatter(b_zs, b_ds, s=3, alpha=0.15, color="teal", label="Data points")
        ax1.plot(sorted_bz, sorted_bpred, color="black", linewidth=2.0, 
                 label=f"Fit: d = {a_b:.1f}/z + {c_b:.3f}")
        ax1.set_xlabel("Depth (z) / mm", fontsize=10)
        ax1.set_ylabel("Normalized Disparity", fontsize=10)
        ax1.set_title(f"Projected Depth Map (Bilinear Interpolation)\nRMSE = {rmse_b:.5f} px", fontsize=12, fontweight="bold")
        ax1.grid(True, alpha=0.2)
        ax1.legend(loc="upper right")
        if args.include_pnp and pnp_fit is not None:
            ax2 = axes[2]
            ax2.scatter(pnp_zs, pnp_ds, s=3, alpha=0.15, color="indigo", label="Data points")
            ax2.plot(sorted_pnpz, sorted_pnppred, color="black", linewidth=2.0, 
                     label=f"Fit: d = {a_pnp:.1f}/z + {c_pnp:.3f}")
            ax2.set_xlabel("Depth (z) / mm", fontsize=10)
            ax2.set_ylabel("Normalized Disparity", fontsize=10)
            ax2.set_title(f"Solve-PnP Geometry Depth (Scaled to Projected)\nRMSE = {rmse_pnp:.5f} px", fontsize=12, fontweight="bold")
            ax2.grid(True, alpha=0.2)
            ax2.legend(loc="upper right")
        
        stems_str = ", ".join([s.stem for s, _ in stacks_to_process[:5]])
        if len(stacks_to_process) > 5:
            stems_str += f"... (total {len(stacks_to_process)})"
            
        fig.suptitle(f"Disparity-Depth Diagnostic: Round vs. Bilinear Projected Depth Sampling\n"
                     f"Dataset: {args.dataset_dir.name} | Views: {args.view_scope} ({len(view_indices)} views) | "
                     f"Checkerboard: {pattern_size} | Stacks: [{stems_str}]", 
                     fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(plot_path)
        plt.close(fig)
        
        print(f"\nSuccessfully generated comparison plot at: {plot_path}")
        print(f"You can view the comparison to see the scatter clustering and precision change.")
    except Exception as e:
        import traceback
        print("\nAn error occurred during execution:")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
