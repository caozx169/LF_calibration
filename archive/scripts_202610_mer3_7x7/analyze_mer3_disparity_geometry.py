"""Compare nominal 7x7 plenoptic geometry with existing checkerboard corners.

Fits a deliberately small central-view camera model and saves diagnostic PnP
poses. These outputs do not replace microlens or production LF calibration.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def pose_row(object_points, image_points, camera, distortion, rvec=None, tvec=None):
    if rvec is None:
        ok, rvec, tvec = cv2.solvePnP(
            object_points, image_points, camera, distortion,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            raise RuntimeError("PnP did not converge")
    rotation, _ = cv2.Rodrigues(rvec)
    xyz = object_points @ rotation.T + tvec.ravel()
    center = rotation @ object_points.mean(axis=0) + tvec.ravel()
    projected, _ = cv2.projectPoints(
        object_points, rvec, tvec, camera, distortion,
    )
    residual = projected.reshape(-1, 2) - image_points.reshape(-1, 2)
    if xyz[:, 2].min() <= 0:
        raise RuntimeError("Checkerboard pose has points behind the camera")
    return {
        "board_center_xyz_m": (center / 1000).tolist(),
        "corner_z_range_m": (np.array([xyz[:, 2].min(), xyz[:, 2].max()]) / 1000).tolist(),
        "rms_px": float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1)))),
        "board_normal_tilt_deg": float(np.degrees(np.arccos(np.clip(abs(rotation[2, 2]), 0, 1)))),
        "rvec": rvec.ravel().tolist(),
        "tvec_mm": tvec.ravel().tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--white-lattice", type=Path, required=True)
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    lattice = json.loads(args.white_lattice.read_text(encoding="utf-8"))
    rows = audit["frames"]
    pitch_sensor_px = (lattice["pitch_column_px"] + lattice["pitch_row_px"]) / 2
    view_h, view_w = lattice["candidate_grid_shape_rows_cols"]
    center_index = audit["sampled_offsets_dv_du"].index([0, 0])
    square_mm = audit["declared_by_user"]["checker_square_mm"]
    # User-supplied objective and MLA specifications, not fitted sensor gaps.
    # Lens: nominal F1.4; system-equivalent wide-open reading about F1.6 through MLA and pixels; lens alone not measured (M17, 2026-11-16).
    # MLA per M13 spec: quartz, pitch 19.18 um, focal 26.85 um, substrate 0.5 mm. The archived
    # 2026-10-12 output (M04) was computed with the rounded 19.0 / 27.0 / 0.6 (errata ER-11).
    main_f_mm, main_f_number, pixel_um = 25.0, 1.4, 2.74
    mla_pitch_um, mla_f_um, substrate_mm = 19.18, 26.85, 0.5
    zero_disparity_m = 1.0  # Illustrative use of user's approximate focus observation.
    spatial_pitch_mm = pitch_sensor_px * pixel_um / 1000
    f_nominal_px = main_f_mm / spatial_pitch_mm
    nominal_camera = np.array([
        [f_nominal_px, 0, (view_w - 1) / 2],
        [0, f_nominal_px, (view_h - 1) / 2],
        [0, 0, 1],
    ], np.float64)
    yy, xx = np.mgrid[:8, :11]
    objects = np.stack([xx, yy, np.zeros_like(xx)], -1).reshape(-1, 3)
    objects = (objects * square_mm).astype(np.float32)
    images = []
    for row in rows:
        folder = args.audit.parent / "frames" / f"{row['index']:02d}_{Path(row['filename']).stem}"
        corners = np.load(folder / "corners_xy.npy")
        if corners.shape != (9, 8, 11, 2) or not np.isfinite(corners).all():
            raise ValueError(f"Unexpected saved corners: {folder}")
        images.append(corners[center_index].reshape(-1, 1, 2).astype(np.float32))

    base_flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO
        | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_ZERO_TANGENT_DIST
        | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3
    )
    models, poses = {}, {}
    for name, flags in [("fit_f_only", base_flags | cv2.CALIB_FIX_K1),
                        ("fit_f_k1", base_flags)]:
        rms, camera, distortion, rvecs, tvecs = cv2.calibrateCamera(
            [objects.copy() for _ in images], images, (view_w, view_h),
            nominal_camera.copy(), np.zeros(5), flags=flags,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-9),
        )
        models[name] = {
            "rms_px": float(rms), "camera_matrix": camera.tolist(),
            "distortion": distortion.ravel().tolist(), "opencv_flags": flags,
        }
        poses[name] = [pose_row(objects, pts, camera, distortion, rv, tv)
                       for pts, rv, tv in zip(images, rvecs, tvecs)]
    baseline_step_mm = main_f_mm * pixel_um / mla_f_um
    baseline_end_mm = 6 * baseline_step_mm
    nominal_coefficient = f_nominal_px * baseline_end_mm / 1000
    chosen_camera = np.array(models["fit_f_k1"]["camera_matrix"])
    fitted_scale_coefficient = chosen_camera[0, 0] * baseline_end_mm / 1000
    output_rows = []
    for i, (row, pts) in enumerate(zip(rows, images)):
        output_rows.append({
            "index": row["index"], "filename": row["filename"],
            "nominal_25mm_pnp": pose_row(objects, pts, nominal_camera, np.zeros(5)),
            "fit_f_only_pose": poses["fit_f_only"][i],
            "fit_f_k1_pose": poses["fit_f_k1"][i],
            "horizontal_end_dx_px": row["horizontal_end_to_end_median_xy_px"][0],
            "vertical_end_dy_px": row["vertical_end_to_end_median_xy_px"][1],
            "edge_width_10_90_px": row["board_preview_metrics"]["edge_width_10_90_px"],
        })
    z = np.array([row["fit_f_k1_pose"]["board_center_xyz_m"][2] for row in output_rows])
    inv_z = 1 / z
    dx = np.array([row["horizontal_end_dx_px"] for row in output_rows])
    dy = np.array([row["vertical_end_dy_px"] for row in output_rows])
    regressions = {}
    for name, selection in [("all20", slice(None)), ("capture_order_first6", slice(0, 6))]:
        slope, intercept = np.polyfit(inv_z[selection], dx[selection], 1)
        regressions[name] = {
            "indices": np.array([row["index"] for row in output_rows])[selection].tolist(),
            "dx_inverse_depth_slope_px_m": float(slope),
            "intercept_px": float(intercept),
            "correlation": float(np.corrcoef(inv_z[selection], dx[selection])[0, 1]),
            "interpretation": "Apparent image motion only; not a certified physical baseline.",
        }
    focus_delta_mm = main_f_mm ** 2 / (1000 * zero_disparity_m - main_f_mm)
    table = []
    for distance_m in [.5, .8, 1, 1.2, 2, 5]:
        table.append({
            "distance_m": distance_m,
            "end_disparity_zero_at_infinity_px": nominal_coefficient / distance_m,
            "end_disparity_zero_at_1m_px": nominal_coefficient * (1 / distance_m - 1 / zero_disparity_m),
        })
    result = {
        "status": "DIAGNOSTIC_GEOMETRY_NOT_PRODUCTION_CALIBRATION",
        "input_audit": str(args.audit.resolve()),
        "user_specs": {"main_f_mm": main_f_mm, "main_f_number": main_f_number,
                       "pixel_um": pixel_um, "mla_model": "MLA-0.019-0.027-C",
                       "mla_pitch_um": mla_pitch_um, "mla_f_um": mla_f_um,
                       "mla_size_mm": [13.36, 13.36], "substrate_thickness_mm": substrate_mm,
                       "square_mm": square_mm, "added_adapter_ring": False,
                       "approximate_focus_at_infinity_ring_m": zero_disparity_m},
        "theory": {
            "model": "Thin-lens standard plenoptic 1.0, air-equivalent b=f_MLA, full pupil, paraxial estimate; actual exit pupil unmeasured.",
            "mla_f_number": mla_f_um / mla_pitch_um,
            "matched_focal_um_from_nominal_pitch": main_f_number * mla_pitch_um,
            "matched_pupil_image_diameter_sensor_px": mla_f_um / main_f_number / pixel_um,
            "measured_lattice_pitch_sensor_px": pitch_sensor_px,
            "spatial_view_pitch_mm": spatial_pitch_mm,
            "nominal_spatial_focal_px": f_nominal_px,
            "entrance_pupil_diameter_mm": main_f_mm / main_f_number,
            "adjacent_baseline_mm": baseline_step_mm,
            "horizontal_end_baseline_mm": baseline_end_mm,
            "adjacent_inverse_depth_coefficient_px_m": nominal_coefficient / 6,
            "end_inverse_depth_coefficient_px_m": nominal_coefficient,
            "end_coefficient_with_fitted_spatial_scale_px_m": fitted_scale_coefficient,
            "one_pixel_angular_defocus_gap_scale_um": pixel_um * mla_f_um / mla_pitch_um,
            "equivalent_image_distance_excess_for_1m_focus_mm": focus_delta_mm,
            "plain_spatial_subsampling_end_phase_px": -6 / pitch_sensor_px,
            "distance_table": table,
        },
        "nominal_camera_matrix": nominal_camera.tolist(),
        "central_view_models": models,
        "model_constraints": "fx=fy; principal point fixed to grid centre; p1=p2=k2=k3=0; compare f-only with f+k1.",
        "board_center_z_range_m": [float(z.min()), float(z.max())],
        "observed_horizontal_inverse_depth_fits": regressions,
        "frames": output_rows,
        "limitations": [
            "Central-view fitted RMS is an in-sample residual, not independent metric-depth accuracy.",
            "Previous white lattice, integer angular samples and CFA interpolation are provisional.",
            "The approximate 1m focus observation is not a measured zero-disparity plane.",
            "MLA-sensor gap, lens exit pupil, MLA principal planes and protective-glass optical thickness are not measured.",
            "The 0.6mm substrate is not a 27um back focal distance; do not infer mechanical extension from the equivalent image-distance error.",
            "The small measured depth slope flags optical angular mixing or decoding errors; it does not uniquely identify either cause.",
        ],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "geometry_diagnostic.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8",
    )
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)
    distance = np.linspace(.5, 2, 400)
    axes[0].plot(distance, abs(nominal_coefficient * (1 / distance - 1)),
                 color="#2563eb", label="理想端点视差，假定零面 1 m")
    axes[0].scatter(z, abs(dx), color="#ef4444", s=32, label="当前解码的左右端表观位移")
    axes[0].set(xlabel="棋盘中心距离 / m", ylabel="子视图像素 / px",
                title="单个近焦平面的小视差可以正常")
    axes[0].legend(fontsize=8)
    inverse = np.linspace(inv_z.min(), inv_z.max(), 100)
    sign = np.sign(regressions["all20"]["dx_inverse_depth_slope_px_m"])
    axes[1].plot(inverse, sign * fitted_scale_coefficient * (inverse - inv_z.mean()),
                 color="#2563eb", label="理想变化（已允许最佳方向及常数对齐）")
    axes[1].scatter(inv_z, dx - dx.mean(), color="#ef4444", s=32, label="实测变化：左右")
    axes[1].scatter(inv_z, dy - dy.mean(), color="#f59e0b", s=24, label="实测变化：上下")
    axes[1].set(xlabel="PnP 逆距离 / (1/m)", ylabel="去掉均值后的端点位移 / px",
                title="跨距离变化仍远小于理想值")
    axes[1].legend(fontsize=8)
    edges = np.array([row["edge_width_10_90_px"] for row in output_rows])
    axes[2].scatter(z, edges, c=np.arange(1, len(rows) + 1), cmap="viridis", s=40)
    for row, distance_m, edge in zip(output_rows, z, edges):
        axes[2].annotate(str(row["index"]), (distance_m, edge), xytext=(4, 3),
                         textcoords="offset points", fontsize=8)
    axes[2].set(xlabel="棋盘中心距离 / m", ylabel="边缘 10–90% 宽度 / px",
                title="最清楚的几张约在 0.8–0.9 m")
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(args.output / "disparity_depth_diagnostic.png", dpi=150)
    plt.close(fig)
    print(json.dumps({"output": str(args.output.resolve()),
                      "K_f_k1": chosen_camera.tolist(),
                      "fit_rms_px": models["fit_f_k1"]["rms_px"],
                      "z_range_m": result["board_center_z_range_m"],
                      "theory": result["theory"], "depth_fits": regressions}, indent=2))


if __name__ == "__main__":
    main()
