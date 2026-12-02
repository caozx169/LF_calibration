"""Freeze a MER3 ideal center lattice from a native white stack."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from algorithms.raw_calib.mla_calibration import fit_global_lattice
from scripts.tools.validate_mer3_centers_geometry import balance_parities, displacement_stats, estimate_grid


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locate_cores(image, prediction):
    """Half-modulation centroid of native CFA-balanced pixels, in 7x7 cells."""
    local = np.full_like(prediction, np.nan)
    dy, dx = np.mgrid[-3:4, -3:4]
    for start in range(0, prediction.shape[0], 24):
        seed = prediction[start:start+24]
        rounded = np.rint(seed).astype(int)
        patches = image[rounded[..., 0, None, None]+dy, rounded[..., 1, None, None]+dx]
        bottom = np.percentile(patches, 15, axis=(-1, -2), keepdims=True)
        peak = patches.max(axis=(-1, -2), keepdims=True)
        weight = np.maximum(patches-(bottom+peak)/2, 0)
        mass = weight.sum(axis=(-1, -2))
        offset = np.stack([(weight*dy).sum(axis=(-1, -2)), (weight*dx).sum(axis=(-1, -2))], axis=-1)
        np.divide(offset, mass[..., None], out=offset, where=mass[..., None] > 0)
        measured = rounded+offset
        valid = (mass > 20) & ((peak-bottom)[..., 0, 0] > 10)
        valid &= np.linalg.norm(measured-seed, axis=-1) < 1.2
        local[start:start+24][valid] = measured[valid]
    return local


def ideal_from_white(mean):
    """White mean (native 4504x4504) -> affine ideal lattice [638,639,(y,x)] and its diagnostics.

    Fourier phase grid on the historical identity rectangle, cropped once by
    [2:-2,2:-2], native half-modulation bright-core centroids, robustly clipped
    global affine fit. Shared by every MER3 white stack since 2026-11-10.
    """
    old_dir = Path("runs/mer3_7x7_20261010/capture_20261010_162124/white_analysis")
    old = np.load(old_dir/"mla_centers_white_candidate_yx.npy")
    old_meta = json.loads((old_dir/"white_lattice_candidate.json").read_text(encoding="utf-8"))
    indices = np.rint(old[..., ::-1] @ np.array(old_meta["reciprocal_vectors_cycles_per_pixel_xy"]).T
                     + old_meta["phase_offset_cycles"])
    balanced, parity_means = balance_parities(mean)
    phase_full, phase_report, _, _ = estimate_grid(balanced, old, indices)
    # Use exactly this crop once; exported ideal centers are ready for +/-3.
    phase = phase_full[2:-2, 2:-2].copy()
    local = locate_cores(balanced, phase)
    initial_valid = np.isfinite(local).all(axis=-1)
    filtered = local.copy()
    for _ in range(3):
        ideal, parameters = fit_global_lattice(filtered, "affine")
        residual = np.linalg.norm(local-ideal, axis=-1)
        values = residual[initial_valid]
        median = np.median(values)
        mad = np.median(np.abs(values-median))
        keep = initial_valid & (residual < max(.6, median+5*1.4826*mad))
        filtered[~keep] = np.nan
    ideal, parameters = fit_global_lattice(filtered, "affine")
    valid = np.isfinite(filtered).all(axis=-1)
    return {"ideal": ideal, "parameters": parameters, "filtered": filtered, "phase": phase, "valid": valid,
            "local": local, "parity_means": parity_means, "phase_report": phase_report, "old": old, "indices": indices}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(4)
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
    metadata = json.loads((args.capture/"capture_metadata.json").read_text(encoding="utf-8"))
    features = metadata["features_before"]
    if (features["DeviceSerialNumber"] != "MAE26070011" or features["PixelFormat"][1] != "BayerRG8"
            or features["OffsetX"] or features["OffsetY"] or features["ReverseX"] or features["ReverseY"]
            or any(features[k] != 1 for k in ("BinningHorizontal", "BinningVertical", "DecimationHorizontal", "DecimationVertical"))):
        raise ValueError("Camera identity/native CFA geometry differs from this calibration")
    files = sorted(args.capture.glob("frame_[0-9][0-9][0-9].tif"))
    if len(files) != metadata["stack_frames"] or len(files) < 3:
        raise ValueError("Expected the complete native stack with at least 3 frames")
    total = np.zeros((4504, 4504), np.uint32)
    for path in files:
        frame = cv2.imread(str(path), -1)
        if frame.shape != total.shape or frame.dtype != np.uint8:
            raise ValueError("Invalid native stack input")
        total += frame
    mean = total.astype(np.float32)/len(files)
    if not np.array_equal(mean, cv2.imread(str(args.capture/"white_mean.tif"), -1)):
        raise ValueError("Stored mean does not equal the native stack arithmetic mean")

    fit = ideal_from_white(mean)
    ideal, parameters, filtered, phase, valid, local = (fit[k] for k in ("ideal", "parameters", "filtered", "phase", "valid", "local"))
    parity_means, phase_report, old, indices = (fit[k] for k in ("parity_means", "phase_report", "old", "indices"))
    if valid.mean() < .99:
        raise ValueError("Insufficient stable native bright-core centers")
    nearest = np.rint(ideal).astype(np.int32)
    if nearest.min() < 3 or nearest.max() > 4500:
        raise ValueError("The exported common crop does not support native +/-3 offsets")
    np.save(args.output/"mla_centers_ideal.npy", ideal)
    np.save(args.output/"mla_centers_local.npy", filtered)
    np.save(args.output/"mla_centers_phase.npy", phase)
    np.save(args.output/"centers_valid_mask.npy", valid)
    np.save(args.output/"angular_offsets_dv_du.npy", np.array([(v,u) for v in range(-3,4) for u in range(-3,4)], np.int16))

    repeatability = []
    for path in files:
        image, _ = balance_parities(cv2.imread(str(path), -1))
        grid, info, _, _ = estimate_grid(image, old, indices)
        row = {"filename": path.name, "sha256": sha(path),
               "difference_from_stack_phase": displacement_stats((grid[2:-2,2:-2]-phase)[..., ::-1]),
               "phase_residual_rms_px": info["phase_tile_residual_rms_sensor_px"]}
        repeatability.append(row)
        print(json.dumps({"frame": path.name, "phase_repeat_p95_px": row["difference_from_stack_phase"]["norm_p50_p95_p99_max_sensor_px"][1]}), flush=True)
    basis = np.array([[parameters["x_beta"][1], parameters["x_beta"][2]],
                      [parameters["y_beta"][1], parameters["y_beta"][2]]])
    residual_stats = displacement_stats((local-ideal)[valid][..., ::-1])
    result = {
        "status": "WHITE_CENTER_LATTICE_READY_FOR_NATIVE_CFA_EXTRACTION",
        "camera": {k: features[k] for k in ("DeviceModelName", "DeviceSerialNumber", "Width", "Height", "PixelFormat", "ExposureTime", "Gain")},
        # f_number is the ring's nominal value; M17 (2026-11-16) reads about F1.6 wide open through MLA and pixels (system-equivalent; lens alone not measured) (errata ER-11).
        "optics_user_confirmed": {"main_lens_mm": 25, "f_number_nominal": 1.4, "only_mla_sensor_gap_changed": True},
        "coordinates": "native full-frame sensor, zero based; float32 [lenslet row,lenslet col,(y,x)]",
        "centers_file": "mla_centers_ideal.npy", "centers_sha256": sha(args.output/"mla_centers_ideal.npy"),
        "shape_rows_cols_yx": list(ideal.shape), "angular_size": 7,
        "already_cropped": True, "crop_from_historical_identity_grid": "[2:-2,2:-2]; DO NOT CROP AGAIN",
        "sampling": "Keep float centers; algorithms.preprocess.view_sampling builds lattice-direction maps and extracts with cv2.remap INTER_LINEAR. Integer bounds below are calibration diagnostics only.",
        "native_round_plus_minus_3_bounds_yx": [nearest.min(axis=(0,1)).tolist(), nearest.max(axis=(0,1)).tolist()],
        "method": "Current 4-frame arithmetic white mean; global CFA balance for localization only; 81-window Fourier initialization; native 7x7 half-modulation bright-core centroids; robustly clipped global affine fit using existing fit_global_lattice",
        "affine_parameters": {k: v.tolist() if isinstance(v,np.ndarray) else v for k,v in parameters.items()},
        "basis_xy_sensor_px": basis.tolist(), "pitch_column_row_sensor_px": np.linalg.norm(basis,axis=0).tolist(),
        "valid_local_centers": int(valid.sum()), "requested_local_centers": int(valid.size),
        "local_minus_ideal": residual_stats,
        "ideal_minus_phase": displacement_stats((ideal-phase)[..., ::-1]),
        "phase_fit": phase_report, "frame_repeatability": repeatability,
        "white_cfa_parity_mean_R_G1_G2_B_dn": parity_means.tolist(),
        "white_preview_rgb_balance": [float((parity_means[1]+parity_means[2])/2/parity_means[0]), 1.,
                                       float((parity_means[1]+parity_means[2])/2/parity_means[3])],
        "source_capture_metadata_sha256": sha(args.capture/"capture_metadata.json"),
        "source_mean_sha256": sha(args.capture/"white_mean.tif"),
        "dark_correction": "none; no current matched dark", "flat_correction": "none; no old per-pixel response reused",
        "geometry_validation": "pending current checkerboards; no K/D or metric depth calibrated",
    }
    (args.output/"calibration.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")

    fig, axes = plt.subplots(3,3,figsize=(10,10),constrained_layout=True)
    for ax,(fy,fx) in zip(axes.ravel(),[(y,x) for y in (.15,.5,.85) for x in (.15,.5,.85)]):
        r,c=round(fy*(ideal.shape[0]-1)),round(fx*(ideal.shape[1]-1))
        cy,cx=np.rint(ideal[r,c]).astype(int); y0,x0=cy-14,cx-14
        patch=mean[y0:y0+28,x0:x0+28]
        ax.imshow(patch,cmap="gray",vmin=0,vmax=np.percentile(patch,99.5),interpolation="nearest",
                  extent=(x0-.5,x0+27.5,y0+27.5,y0-.5))
        points=ideal[r-2:r+3,c-2:c+3].reshape(-1,2)
        ax.scatter(points[:,1],points[:,0],s=30,c="#22d3ee",marker="x",linewidths=1)
        ax.set(xlim=(x0-.5,x0+27.5),ylim=(y0+27.5,y0-.5),title=f"y={fy:.2f}, x={fx:.2f}")
        ax.tick_params(labelsize=7)
    fig.suptitle("MER3 当前 centers ideal：四帧白场、局部亮核定位与全局仿射格点\n青×为冻结的理想格点；原生Bayer像素无去马赛克",fontsize=14)
    fig.savefig(args.output/"centers_ideal_native_overlay.png",dpi=150)
    plt.close(fig)
    print(json.dumps({k:result[k] for k in ("status","shape_rows_cols_yx","pitch_column_row_sensor_px","valid_local_centers","local_minus_ideal","ideal_minus_phase")}),flush=True)


if __name__=="__main__":main()
