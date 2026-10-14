"""Re-estimate 1031's camera pose using 1222's intrinsics (K matrix).

.. deprecated::
    This script is superseded by the ``center_calib.intrinsic_source`` config
    field.  Use ``python pipelines/run_center_calib.py --config dataset_20251031``
    instead, which reads ``intrinsic_source`` from the config and runs the PnP
    path automatically.  This script is kept for reference only.

Rationale: 1031's K was calibrated with a printed checkerboard (low precision),
resulting in ~7% fx bias. Since both datasets use the same camera+lens, 1222's K
(calibrated with a precision board) is more trustworthy.

This script:
1. Loads 1031's 2D-3D correspondences (camCoord, pcCoord)
2. Uses 1222's K to re-run PnP
3. Saves a new iniCamPose.mat
4. Leaves z projection to pipelines/run_project_prefield_depths.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import tifffile as tif
from scipy.io import loadmat, savemat


def reestimate_pose(cam_2d: np.ndarray, pc_3d: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run PnP with RANSAC to estimate R_w2c and t_w2c."""
    # OpenCV solvePnPRansac: X_cam = R @ X_world + t
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        pc_3d.astype(np.float64),
        cam_2d.astype(np.float64),
        K.astype(np.float64),
        distCoeffs=None,  # assume undistorted (cleanIntrinsics in original code)
        reprojectionError=10.0,
        iterationsCount=1000,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        raise RuntimeError("PnP failed")

    R_w2c, _ = cv2.Rodrigues(rvec)
    t_w2c = tvec.flatten()

    # Refine with all inliers
    inlier_mask = np.zeros(len(cam_2d), dtype=bool)
    inlier_mask[inliers.flatten()] = True
    _, rvec_ref, tvec_ref = cv2.solvePnP(
        pc_3d[inlier_mask].astype(np.float64),
        cam_2d[inlier_mask].astype(np.float64),
        K.astype(np.float64),
        distCoeffs=None,
        rvec=rvec,
        tvec=tvec,
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    R_w2c, _ = cv2.Rodrigues(rvec_ref)
    t_w2c = tvec_ref.flatten()

    return R_w2c, t_w2c, inlier_mask


def compute_reprojection_error(cam_2d, pc_3d, K, R, t):
    """Compute per-point reprojection error."""
    projected = (K @ (R @ pc_3d.T + t.reshape(3, 1))).T
    projected_2d = projected[:, :2] / projected[:, 2:3]
    return np.sqrt(np.sum((projected_2d - cam_2d) ** 2, axis=1))


def regenerate_z_proj(remap_dir: Path, K: np.ndarray, R: np.ndarray, t: np.ndarray,
                      width: int, height: int) -> int:
    """Re-generate z_proj files using the new camera pose."""
    # Import here to avoid top-level dependency
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from algorithms.depth_projection.project_depth import mesh_gen, mesh_depth_project

    count = 0
    for z_path in sorted(remap_dir.glob("*_z.tif")):
        if "_z_proj" in z_path.name:
            continue
        name = z_path.stem.replace("_z", "")
        x_path = remap_dir / f"{name}_x.tif"
        y_path = remap_dir / f"{name}_y.tif"
        out_path = remap_dir / f"{name}_z_proj.tif"

        if not x_path.exists() or not y_path.exists():
            print(f"  SKIP {name}: missing x/y files")
            continue

        x = tif.imread(str(x_path))
        y = tif.imread(str(y_path))
        z = tif.imread(str(z_path))

        mesh = mesh_gen(x, -y, z)
        vertices = mesh["vertices"] / 1e3  # mm -> m
        faces = mesh["faces"]

        # t is in mm from PnP (scanner coords are in mm), need to convert
        depth = mesh_depth_project(vertices, faces, K, R, (t / 1e3).reshape(3, 1), width, height)
        tif.imwrite(str(out_path), (1000 * depth).astype(np.float32))
        count += 1
        print(f"  {name}_z_proj.tif  depth range: [{depth[depth>0].min()*1000:.0f}, {depth[depth>0].max()*1000:.0f}] mm")

    return count


def main():
    # Paths
    icp_1031_path = r"D:\BBNC\Dataset\20251031\noscan3\center_calib_assets\iniCamPose.mat"
    icp_1222_path = r"D:\BBNC\Dataset\20251222\center_calib_assets\iniCamPose.mat"
    output_dir = Path(r"D:\BBNC\Dataset\20251031\noscan3\center_calib_assets")

    # Load data
    icp_1031 = loadmat(icp_1031_path)
    icp_1222 = loadmat(icp_1222_path)

    cam_2d = np.asarray(icp_1031["camCoord"]).astype(np.float64)
    pc_3d = np.asarray(icp_1031["pcCoord"]).astype(np.float64)
    K_old = np.asarray(icp_1031["K"]).reshape(3, 3)
    K_new = np.asarray(icp_1222["K"]).reshape(3, 3)

    print("=== Re-estimating 1031 camera pose with 1222's intrinsics ===")
    print(f"Input: {cam_2d.shape[0]} 2D-3D correspondences")
    print(f"K_old (1031): fx={K_old[0,0]:.1f}  fy={K_old[1,1]:.1f}  cx={K_old[0,2]:.1f}  cy={K_old[1,2]:.1f}")
    print(f"K_new (1222): fx={K_new[0,0]:.1f}  fy={K_new[1,1]:.1f}  cx={K_new[0,2]:.1f}  cy={K_new[1,2]:.1f}")
    print()

    # Step 1: Re-run PnP
    R_new, t_new, inlier_mask = reestimate_pose(cam_2d, pc_3d, K_new)

    # Compare reprojection errors
    R_old = np.asarray(icp_1031["R_w2c"]).reshape(3, 3)
    t_old = np.asarray(icp_1031["t_w2c"]).flatten()
    err_old = compute_reprojection_error(cam_2d, pc_3d, K_old, R_old, t_old)
    err_new = compute_reprojection_error(cam_2d, pc_3d, K_new, R_new, t_new)

    print(f"Reprojection error (old K, old R/t): mean={err_old.mean():.2f}  median={np.median(err_old):.2f}  max={err_old.max():.2f}")
    print(f"Reprojection error (new K, new R/t): mean={err_new.mean():.2f}  median={np.median(err_new):.2f}  max={err_new.max():.2f}")
    print(f"Inliers: {inlier_mask.sum()} / {len(cam_2d)}")
    print()

    # Step 2: Build and save new iniCamPose.mat
    # Backup old file
    backup_path = output_dir / "iniCamPose_backup_1031K.mat"
    if not backup_path.exists():
        shutil.copy2(icp_1031_path, backup_path)
        print(f"Backed up original to {backup_path}")

    T = np.eye(4)
    T[:3, :3] = R_new
    T[:3, 3] = t_new
    P = K_new @ T[:3, :]

    save_dict = {
        "K": K_new,
        "T": T,
        "P": P,
        "R_w2c": R_new,
        "t_w2c": t_new,
        "pcCoord": pc_3d,
        "camCoord": cam_2d,
        "inlierIdx": np.where(inlier_mask)[0].reshape(-1, 1),
        "reproj_error": err_new,
    }
    savemat(icp_1031_path, save_dict)
    print(f"Saved updated iniCamPose.mat to {icp_1031_path}")
    print(f"  R_new:\n{R_new}")
    print(f"  t_new: {t_new}")
    print()

    # Step 3: Regenerate z_proj for all checker directories
    remap_dirs = [
        Path(r"D:\BBNC\Dataset\20251031\noscan3\checkboard_remap"),
        Path(r"D:\BBNC\Dataset\20251031\noscan3\checkboard2_remap"),
    ]
    # Image size for center view: crop_h=768, crop_w=1024 (from config)
    width, height = 1024, 768

    for remap_dir in remap_dirs:
        if not remap_dir.exists():
            print(f"SKIP {remap_dir}: not found")
            continue
        print(f"Regenerating z_proj in {remap_dir.name}...")
        n = regenerate_z_proj(remap_dir, K_new, R_new, t_new, width, height)
        print(f"  Done: {n} files regenerated")
        print()

    print("=== All done. Ready to re-run field calibration. ===")


if __name__ == "__main__":
    main()
