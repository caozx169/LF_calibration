"""Inspect a Bayer white RAW and estimate a provisional square MLA lattice.

The phase of the white-response fundamental is an initialization proxy, not an
independent measurement of optical axes or a completed geometric calibration.
Input sensor pixels are never modified. CFA parity balancing is only used for
this white-image diagnostic; it is not a colour decoder or a saved flat field.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import tifffile
from scipy.optimize import least_squares

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def fundamental_vectors(image: np.ndarray, expected_pitch: float) -> np.ndarray:
    height, width = image.shape
    side = min(1024, height // 2 * 2, width // 2 * 2)
    y, x = (height - side) // 2, (width - side) // 2
    patch = image[y:y + side, x:x + side].copy()
    patch -= cv2.GaussianBlur(patch, (0, 0), expected_pitch)
    window = np.outer(np.hanning(side), np.hanning(side))
    power = np.abs(np.fft.fftshift(np.fft.fft2(patch * window))) ** 2
    frequency = np.fft.fftshift(np.fft.fftfreq(side))
    fy, fx = np.meshgrid(frequency, frequency, indexing="ij")
    lower, upper = 1 / (expected_pitch * 1.4), 1 / (expected_pitch * 0.7)
    masks = [
        (fx > lower) & (fx < upper) & (np.abs(fy) < lower * 0.3),
        (fy > lower) & (fy < upper) & (np.abs(fx) < lower * 0.3),
    ]
    vectors = []
    for mask in masks:
        iy, ix = np.unravel_index(np.argmax(np.where(mask, power, -1)), power.shape)
        vectors.append([frequency[ix], frequency[iy]])
    return np.asarray(vectors)


def phase_lattice(image: np.ndarray, initial: np.ndarray, tile_count: int = 9):
    height, width = image.shape
    side = min(512, height // 2 * 2, width // 2 * 2)
    xs = np.linspace(side // 2, width - side // 2, tile_count).astype(int)
    ys = np.linspace(side // 2, height - side // 2, tile_count).astype(int)
    phases = np.zeros((2, tile_count, tile_count))
    amplitudes = np.zeros_like(phases)
    window = np.outer(np.hanning(side), np.hanning(side))
    for row, cy in enumerate(ys):
        for col, cx in enumerate(xs):
            y0, x0 = cy - side // 2, cx - side // 2
            patch = image[y0:y0 + side, x0:x0 + side].copy()
            patch -= cv2.GaussianBlur(patch, (0, 0), 8)
            yy, xx = np.mgrid[y0:y0 + side, x0:x0 + side]
            for axis, (fx, fy) in enumerate(initial):
                value = np.sum(patch * window * np.exp(-2j * np.pi * (fx * xx + fy * yy)))
                phases[axis, row, col] = np.angle(value)
                amplitudes[axis, row, col] = abs(value) / window.sum()
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    scale = max(height, width)
    design = np.column_stack([
        np.ones(xx.size), (xx.ravel() - width / 2) / scale,
        (yy.ravel() - height / 2) / scale,
    ])
    fitted_vectors, offsets, phase_residuals = [], [], []
    for axis in range(2):
        phase = np.unwrap(np.unwrap(phases[axis], axis=1), axis=0).ravel()
        weight = np.sqrt(np.clip(amplitudes[axis].ravel() / np.median(amplitudes[axis]), 0.1, 3))
        beta = np.linalg.lstsq(design * weight[:, None], phase * weight, rcond=None)[0]
        fit = least_squares(lambda value: (design @ value - phase) * weight,
                            beta, loss="soft_l1", f_scale=0.05)
        beta = fit.x
        fitted_vectors.append(initial[axis] + beta[1:] / (2 * np.pi * scale))
        phase_at_origin = beta[0] - beta[1] * width / (2 * scale) - beta[2] * height / (2 * scale)
        offsets.append(phase_at_origin / (2 * np.pi))
        phase_residuals.append(phase - design @ beta)
    vectors = np.asarray(fitted_vectors)
    basis = np.linalg.inv(vectors)
    equivalent_xy = (basis @ (np.asarray(phase_residuals) / (2 * np.pi))).T
    return vectors, np.asarray(offsets), basis, equivalent_xy, np.stack([xx, yy], axis=-1)


def rectangular_centers(vectors, offsets, basis, shape, angular_margin):
    height, width = shape
    corners = np.asarray([[0, 0], [width - 1, 0], [0, height - 1], [width - 1, height - 1]])
    indices = corners @ vectors.T + offsets
    cols = np.arange(np.ceil(indices[:, 0].min()), np.floor(indices[:, 0].max()) + 1)
    rows = np.arange(np.ceil(indices[:, 1].min()), np.floor(indices[:, 1].max()) + 1)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    xy = (np.stack([cc, rr], axis=-1) - offsets) @ basis.T
    valid = ((xy[..., 0] >= angular_margin) & (xy[..., 0] <= width - 1 - angular_margin)
             & (xy[..., 1] >= angular_margin) & (xy[..., 1] <= height - 1 - angular_margin))
    while not valid.all():
        counts = [(~valid[0]).sum(), (~valid[-1]).sum(), (~valid[:, 0]).sum(), (~valid[:, -1]).sum()]
        edge = int(np.argmax(counts))
        selection = [(slice(1, None), slice(None)), (slice(None, -1), slice(None)),
                     (slice(None), slice(1, None)), (slice(None), slice(None, -1))][edge]
        xy, valid = xy[selection], valid[selection]
        if not valid.size:
            raise RuntimeError("No rectangular grid fits within the sensor margins")
    return xy.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--angular-size", type=int, default=7)
    args = parser.parse_args()
    if args.angular_size < 3 or args.angular_size % 2 != 1:
        raise ValueError("angular-size must be an odd number >= 3")
    raw = tifffile.imread(args.raw)
    if raw.ndim != 2 or raw.dtype.kind != "u":
        raise ValueError("Expected an unsigned, two-dimensional native sensor RAW")
    args.output.mkdir(parents=True, exist_ok=True)
    image = raw.astype(np.float32)
    medians = np.asarray([np.median(image[dy::2, dx::2]) for dy in range(2) for dx in range(2)])
    if np.any(medians <= 0):
        raise ValueError("CFA parity has no usable white response")
    for (dy, dx), value in zip([(0, 0), (0, 1), (1, 0), (1, 1)], medians):
        image[dy::2, dx::2] *= float(np.mean(medians) / value)
    initial = fundamental_vectors(image, args.angular_size)
    vectors, offsets, basis, residuals, tiles = phase_lattice(image, initial)
    margin = args.angular_size // 2
    centers_xy = rectangular_centers(vectors, offsets, basis, raw.shape, margin)
    np.save(args.output / "mla_centers_white_candidate_yx.npy", centers_xy[..., ::-1])
    center_response = cv2.remap(image, centers_xy[..., 0], centers_xy[..., 1], cv2.INTER_LINEAR)
    response = np.zeros((args.angular_size, args.angular_size))
    for row, dv in enumerate(range(-margin, margin + 1)):
        for col, du in enumerate(range(-margin, margin + 1)):
            view = cv2.remap(image, centers_xy[..., 0] + du, centers_xy[..., 1] + dv, cv2.INTER_LINEAR)
            response[row, col] = np.median(view / np.maximum(center_response, 1e-6))
    distances = np.linalg.norm(residuals, axis=1)
    summary = {
        "status": "WHITE_PHASE_LATTICE_INITIALIZATION_ONLY",
        "raw_path": str(args.raw.resolve()), "raw_shape_h_w": list(raw.shape), "raw_dtype": str(raw.dtype),
        "saturated_pixels": int((raw == np.iinfo(raw.dtype).max).sum()),
        "coordinate_convention": "native sensor, zero based; saved centers [row, col, (y,x)]",
        "cfa_parity_medians": medians.tolist(),
        "diagnostic_cfa_normalization": "global parity median balance on white only; not RGB demosaicing or radiometric calibration",
        "reciprocal_vectors_cycles_per_pixel_xy": vectors.tolist(), "phase_offset_cycles": offsets.tolist(),
        "column_step_xy_px": basis[:, 0].tolist(), "row_step_xy_px": basis[:, 1].tolist(),
        "pitch_column_px": float(np.linalg.norm(basis[:, 0])), "pitch_row_px": float(np.linalg.norm(basis[:, 1])),
        "column_angle_deg": float(np.degrees(np.arctan2(basis[1, 0], basis[0, 0]))),
        "row_tilt_from_vertical_deg": float(np.degrees(np.arctan2(basis[0, 1], basis[1, 1]))),
        "tile_phase_equivalent_rms_px": float(np.sqrt(np.mean(distances ** 2))),
        "tile_phase_equivalent_p95_px": float(np.percentile(distances, 95)),
        "tile_count": int(tiles.shape[0] * tiles.shape[1]), "candidate_grid_shape_rows_cols": list(centers_xy.shape[:2]),
        "angular_size": args.angular_size, "angular_offsets_sensor_pixels": list(range(-margin, margin + 1)),
        "diagnostic_white_response_relative_to_center": response.tolist(),
        "limitations": ["White harmonic centers are response-phase proxies, not validated optical axes.",
                        "Phase fit residual is not independent center accuracy or checkerboard reprojection error.",
                        "No dark subtraction, exposure-response fit, per-colour reconstruction, intrinsic/distortion or depth calibration performed.",
                        "Candidate centers and 49 white responses do not establish valid scene decoding or all corner-ray usability."],
    }
    (args.output / "white_lattice_candidate.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    height, width = raw.shape
    cy, cx = height // 2, width // 2
    side = 80
    y0, x0 = cy - side // 2, cx - side // 2
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes[0, 0].imshow(raw[y0:y0 + side, x0:x0 + side], cmap="gray", interpolation="nearest")
    axes[0, 0].set_title("Native Bayer RAW: central 80 x 80 sensor pixels")
    axes[0, 1].imshow(image[y0:y0 + side, x0:x0 + side], cmap="gray", interpolation="nearest")
    inside = ((centers_xy[..., 0] >= x0) & (centers_xy[..., 0] < x0 + side)
              & (centers_xy[..., 1] >= y0) & (centers_xy[..., 1] < y0 + side))
    points = centers_xy[inside]
    axes[0, 1].scatter(points[:, 0] - x0, points[:, 1] - y0, s=25, marker="+", color="red", linewidths=0.9)
    axes[0, 1].set_title("CFA-balanced white + candidate response-phase centers")
    display = axes[1, 0].imshow(response, cmap="viridis", vmin=0, vmax=max(1, response.max()))
    for row in range(args.angular_size):
        for col in range(args.angular_size):
            axes[1, 0].text(col, row, f"{response[row, col]:.2f}", ha="center", va="center", fontsize=9,
                            color="white" if response[row, col] < 0.5 else "black")
    axes[1, 0].set_xticks(range(args.angular_size), range(-margin, margin + 1))
    axes[1, 0].set_yticks(range(args.angular_size), range(-margin, margin + 1))
    axes[1, 0].set_xlabel("du (sensor pixels)")
    axes[1, 0].set_ylabel("dv (sensor pixels)")
    axes[1, 0].set_title(f"Diagnostic {args.angular_size} x {args.angular_size} white response / central response")
    fig.colorbar(display, ax=axes[1, 0], fraction=0.046)
    extent = (0, width, height, 0)
    axes[1, 1].imshow(cv2.resize(image, (600, 600)), cmap="gray", extent=extent)
    quiver = axes[1, 1].quiver(tiles[..., 0], tiles[..., 1], residuals[:, 0].reshape(tiles.shape[:2]),
                              residuals[:, 1].reshape(tiles.shape[:2]), np.linalg.norm(residuals, axis=1).reshape(tiles.shape[:2]),
                              cmap="plasma", angles="xy")
    axes[1, 1].set_title("Tile phase residuals: visualization autoscaled")
    fig.colorbar(quiver, ax=axes[1, 1], fraction=0.046, label="equivalent sensor pixels")
    fig.suptitle(f"White RAW diagnostic - pitch {summary['pitch_column_px']:.5f} / {summary['pitch_row_px']:.5f} px\n"
                 "Initialization candidate only; no geometric calibration declared", fontsize=12)
    fig.tight_layout()
    fig.savefig(args.output / "white_lattice_diagnostic.png", dpi=130)
    plt.close(fig)
    print(json.dumps({key: summary[key] for key in ["status", "pitch_column_px", "pitch_row_px", "column_angle_deg",
                     "row_tilt_from_vertical_deg", "tile_phase_equivalent_rms_px", "tile_phase_equivalent_p95_px",
                     "candidate_grid_shape_rows_cols", "saturated_pixels"]}))


if __name__ == "__main__":
    main()
