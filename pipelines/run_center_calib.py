from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scipy.io import loadmat, savemat

from project_contracts import (
    ROOT as REPO_ROOT,
    center_asset_paths,
    checkerboard_set,
    depth_cache_dir,
    ensure_dir,
    load_config,
    matlab_quote,
    resolve_intrinsic_source,
    resolve_viewidxs,
    validate_center_calib_assets,
    validate_raw_calib_assets,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    return parser


# ---------------------------------------------------------------------------
# PnP path: borrow K from another dataset, re-estimate extrinsics only
# ---------------------------------------------------------------------------

def _reestimate_pose(
    cam_2d: np.ndarray,
    pc_3d: np.ndarray,
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run PnP with RANSAC to estimate R_w2c and t_w2c."""
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        pc_3d.astype(np.float64),
        cam_2d.astype(np.float64),
        K.astype(np.float64),
        distCoeffs=None,
        reprojectionError=10.0,
        iterationsCount=1000,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        raise RuntimeError("PnP failed")

    R_w2c, _ = cv2.Rodrigues(rvec)
    inlier_mask = np.zeros(len(cam_2d), dtype=bool)
    inlier_mask[inliers.flatten()] = True

    # Refine with all inliers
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


def _compute_reprojection_error(
    cam_2d: np.ndarray,
    pc_3d: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Compute per-point reprojection error in pixels."""
    projected = (K @ (R @ pc_3d.T + t.reshape(3, 1))).T
    projected_2d = projected[:, :2] / projected[:, 2:3]
    return np.sqrt(np.sum((projected_2d - cam_2d) ** 2, axis=1))


def run_intrinsic_transfer(
    config: dict,
    source_mat_path: Path,
    matlab_staging_path: Path,
    canonical_path: Path,
) -> None:
    """Borrow K from *source_mat_path* and re-estimate extrinsics via PnP.

    Reads correspondences from *matlab_staging_path* (the temp MATLAB output),
    writes PnP result to its own staging file, then atomically promotes to
    *canonical_path*.  If this function raises, canonical is untouched.
    """
    source_spec = config["paths"]["center_calib"]["intrinsic_source"]

    if not matlab_staging_path.exists():
        raise FileNotFoundError(
            f"intrinsic_source transfer requires MATLAB staging mat "
            f"with camCoord/pcCoord: {matlab_staging_path}"
        )

    # Backup the canonical mat if it exists (once only)
    backup_path = canonical_path.parent / "iniCamPose_before_intrinsic_transfer.mat"
    if canonical_path.exists() and not backup_path.exists():
        shutil.copy2(canonical_path, backup_path)
        print(f"Backed up original to {backup_path}")

    current = loadmat(str(matlab_staging_path))
    source = loadmat(str(source_mat_path))

    cam_2d = np.asarray(current["camCoord"]).astype(np.float64)
    pc_3d = np.asarray(current["pcCoord"]).astype(np.float64)
    K_old = np.asarray(current["K"]).reshape(3, 3)
    K_new = np.asarray(source["K"]).reshape(3, 3)

    print("=== Intrinsic transfer: re-estimating extrinsics with borrowed K ===")
    print(f"  source: {source_spec}  ({source_mat_path})")
    print(f"  correspondences: {cam_2d.shape[0]} points")
    print(f"  K_old: fx={K_old[0,0]:.1f}  fy={K_old[1,1]:.1f}")
    print(f"  K_new: fx={K_new[0,0]:.1f}  fy={K_new[1,1]:.1f}")

    # Re-estimate extrinsics
    R_new, t_new, inlier_mask = _reestimate_pose(cam_2d, pc_3d, K_new)

    # Compare reprojection errors
    R_old = np.asarray(current["R_w2c"]).reshape(3, 3)
    t_old = np.asarray(current["t_w2c"]).flatten()
    err_old = _compute_reprojection_error(cam_2d, pc_3d, K_old, R_old, t_old)
    err_new = _compute_reprojection_error(cam_2d, pc_3d, K_new, R_new, t_new)

    print(f"  reproj (old K): mean={err_old.mean():.3f}  median={np.median(err_old):.3f}  p95={np.percentile(err_old, 95):.3f}")
    print(f"  reproj (new K): mean={err_new.mean():.3f}  median={np.median(err_new):.3f}  p95={np.percentile(err_new, 95):.3f}")
    print(f"  inliers: {inlier_mask.sum()} / {len(cam_2d)}")

    # Build transfer result
    T = np.eye(4)
    T[:3, :3] = R_new
    T[:3, 3] = t_new
    P = K_new @ T[:3, :]

    # Preserve non-conflicting MATLAB diagnostic fields (P2 fix)
    transfer_keys = {"K", "T", "P", "R_w2c", "t_w2c", "pcCoord", "camCoord",
                     "inlierIdx", "reproj_error", "intrinsic_source",
                     "intrinsic_source_mat"}
    save_dict = {}
    for key, val in current.items():
        if key.startswith("__"):
            continue
        if key not in transfer_keys:
            save_dict[key] = val
    save_dict.update({
        "K": K_new,
        "T": T,
        "P": P,
        "R_w2c": R_new,
        "t_w2c": t_new,
        "pcCoord": pc_3d,
        "camCoord": cam_2d,
        "inlierIdx": (np.where(inlier_mask)[0] + 1).reshape(-1, 1),  # 1-based (MATLAB convention)
        "reproj_error": err_new,
        "intrinsic_source": np.asarray([source_spec], dtype=object),
        "intrinsic_source_mat": np.asarray([str(source_mat_path)], dtype=object),
    })

    # Atomic staging: write to PnP temp, then promote to canonical
    pnp_staging = canonical_path.parent / "iniCamPose_transfer_staging.mat"
    savemat(str(pnp_staging), save_dict)
    os.replace(str(pnp_staging), str(canonical_path))
    print(f"  saved (atomic): {canonical_path}")


# ---------------------------------------------------------------------------
# MATLAB path: full center calibration (existing behaviour)
# ---------------------------------------------------------------------------

def run_matlab_center_calib(
    config: dict, assets: dict, diagnostics_dir: Path, output_path: Path | None = None,
) -> None:
    """Run the standard MATLAB center calibration pipeline.

    *output_path* overrides where MATLAB writes ``iniCamPose.mat``.
    Defaults to ``assets["calibration_mat"]`` for backward compatibility.
    """
    savename = output_path or assets["calibration_mat"]
    checkerboard_cfg = config["checkerboard"]
    matlab_cfg = config["matlab"]
    source = checkerboard_set(config, checkerboard_cfg["center_calib_source"])
    cache_dir = depth_cache_dir(config, source["name"])
    if not cache_dir.exists():
        raise FileNotFoundError(f"center calibration requires private depth cache: {cache_dir}")
    viewidxs = resolve_viewidxs(checkerboard_cfg["view_spec"], config["preprocess"]["Nnum"])
    center_viewidx = (config["preprocess"]["Nnum"] // 2) * config["preprocess"]["Nnum"] + config["preprocess"]["Nnum"] // 2
    if center_viewidx not in viewidxs:
        raise ValueError(f"checkerboard.view_spec must include the center viewidx {center_viewidx} for center calibration")
    stage_config = {
        "rootpath": str(source["preprocess_dir"]),
        "depthCacheRoot": str(cache_dir),
        "squareSize": checkerboard_cfg["square_size"],
        "Nnum": config["preprocess"]["Nnum"],
        "viewSpec": checkerboard_cfg["view_spec"],
        "centerViewStackIndex": viewidxs.index(center_viewidx) + 1,
        "focal": checkerboard_cfg["center_focal_m"] / checkerboard_cfg["pixel_size_m"] / config["preprocess"]["Nnum"],
        "savename": str(savename),
        "showFigures": 1 if matlab_cfg["show_figures"] else 0,
        "saveFigures": 1 if matlab_cfg["save_figures"] else 0,
        "diagnosticsDir": str(diagnostics_dir),
    }
    savemat(assets["stage_config_mat"], stage_config)
    matlab_expr = (
        f"addpath('{matlab_quote(REPO_ROOT / 'algorithms' / 'center_calib_matlab')}'); "
        f"run_center_calibration('{matlab_quote(assets['stage_config_mat'])}');"
    )
    subprocess.run(["matlab", "-batch", matlab_expr], check=True)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    validate_raw_calib_assets(config)
    assets = center_asset_paths(config)
    ensure_dir(assets["asset_dir"])
    diagnostics_dir = ensure_dir(assets["asset_dir"] / "diagnostics")
    canonical_mat = assets["calibration_mat"]

    source_mat = resolve_intrinsic_source(config)

    if source_mat is not None:
        # Atomic path: MATLAB writes to staging, PnP reads staging and
        # atomically promotes to canonical.  If PnP fails, canonical is
        # untouched (still holds the previous valid result).
        matlab_staging = canonical_mat.parent / "iniCamPose_matlab_staging.mat"
        run_matlab_center_calib(config, assets, diagnostics_dir, output_path=matlab_staging)
        run_intrinsic_transfer(config, source_mat, matlab_staging, canonical_mat)
    else:
        # No transfer — MATLAB writes directly to canonical (safe; no
        # downstream PnP step that could fail).
        run_matlab_center_calib(config, assets, diagnostics_dir)

    validate_center_calib_assets(config)


if __name__ == '__main__':
    main()
