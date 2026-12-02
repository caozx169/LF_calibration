"""Incrementally measure saved MER3 white bursts with existing float observers.

No hardware access. RAW SHA256 is checked against capture metadata. Lattice
fitting uses calibrate_mer3_centers_ideal.ideal_from_white; intensity extraction
uses decode_mer3_subaperture.extract_gray_views; widths use the established
half_width interpolation. The first burst fixes response-extraction CFA gains
and the reference lattice. The lattice fitter uses each burst's own global CFA
normalization. Fixed and independently refitted lattices are both reported;
their comparison alone does not remove pixel/CFA/interpolation phase effects. No dark subtraction,
mechanical gap estimate, or causal thermal conclusion is made here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for _p in (str(_HERE), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.tools.calibrate_mer3_centers_ideal import ideal_from_white
from scripts.tools.decode_mer3_subaperture import extract_gray_views
from inspect_mer3_aperture_sweep import half_width


OFFSETS = np.array([(v, u) for v in range(-3, 4) for u in range(-3, 4)], np.float32)


def source_fingerprint():
    paths = {Path(__file__), Path(ideal_from_white.__code__.co_filename),
             Path(extract_gray_views.__code__.co_filename), Path(half_width.__code__.co_filename),
             Path("algorithms/preprocess/view_sampling.py"),
             Path("algorithms/raw_calib/mla_calibration.py"),
             Path("scripts/tools/validate_mer3_centers_geometry.py"),
             Path("scripts/tools/inspect_lf_white_raw.py"),
             Path("runs/mer3_7x7_20261010/capture_20261010_162124/white_analysis/mla_centers_white_candidate_yx.npy"),
             Path("runs/mer3_7x7_20261010/capture_20261010_162124/white_analysis/white_lattice_candidate.json")}
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def check_source(path, metadata):
    files = []
    for row in metadata["frames"]:
        file = path / Path(row["raw"]).name
        if file.stat().st_size != row["bytes"] or row["bytes"] != 4504**2:
            raise ValueError(f"Unexpected RAW size: {file}")
        if hashlib.sha256(file.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"SHA256 mismatch: {file}")
        files.append(file)
    if not files:
        raise ValueError("Empty burst")
    return files


def dump(path, value):
    def numpy_value(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"Cannot serialize {type(item).__name__}")
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=numpy_value), encoding="utf-8")
    temp.replace(path)


def load_burst(path):
    metadata = json.loads((path / "sample.json").read_text(encoding="utf-8"))
    total = np.zeros((4504, 4504), np.float32)
    files = check_source(path, metadata)
    for file in files:
        total += np.fromfile(file, np.uint8).reshape(4504, 4504)
    return metadata, total / len(files)


def response(mean, centers, parity_means):
    # Only central-third lenslets are needed; keep their original float coordinates.
    h, w = centers.shape[:2]
    subgrid = centers[h//3:2*h//3, w//3:2*w//3]
    gray, _ = extract_gray_views(mean, subgrid, OFFSETS, parity_means)
    W = gray.mean(axis=(1, 2)).reshape(7, 7)
    normalized = W / W[3, 3]
    result = {"response_dn": W.tolist(), "center_normalized_response": normalized.tolist()}
    for axis, profile in (("u", normalized[3]), ("v", normalized[:, 3])):
        result[f"peak_index_{axis}"] = int(np.argmax(profile))
        result[f"fwhm_{axis}_px"] = half_width(profile, float(profile.max()) / 2)
        # Pure shape diagnostic, not a uniform-light decomposition or dark correction.
        threshold = float((profile.min() + profile.max()) / 2)
        result[f"width_at_half_range_{axis}_px"] = half_width(profile, threshold)
    return result


def analyze(run):
    out = run / "analysis"
    out.mkdir(exist_ok=True)
    fingerprint = source_fingerprint()
    first_meta, first_mean = load_burst(run / "sample_0000")
    ref_file = out / "reference_centers.npy"
    ref_info_file = out / "reference.json"
    ref_info = json.loads(ref_info_file.read_text(encoding="utf-8")) if ref_info_file.exists() else None
    if ref_file.exists() and ref_info is not None and ref_info.get("source_fingerprint") == fingerprint:
        reference = np.load(ref_file)
        if ref_info["first_source_sha256"] != [r["sha256"] for r in first_meta["frames"]]:
            raise ValueError("Reference belongs to a different first burst")
    else:
        first_fit = ideal_from_white(first_mean)
        reference = first_fit["ideal"]
        if first_fit["valid"].mean() < .99:
            raise ValueError("First burst has insufficient stable bright cores")
        np.save(ref_file, reference)
        ref_info = {"first_source_sha256": [r["sha256"] for r in first_meta["frames"]],
                    "source_fingerprint": fingerprint,
                    "parameters": first_fit["parameters"],
                    "parity_means_R_G1_G2_B": [float(first_mean[y::2, x::2].mean())
                                               for y, x in ((0, 0), (0, 1), (1, 0), (1, 1))]}
        dump(ref_info_file, ref_info)
    del first_mean
    rows = []
    for path in sorted(run.glob("sample_[0-9][0-9][0-9][0-9]")):
        result_file = out / (path.name + ".json")
        if not (path / "sample.json").exists():
            continue
        metadata = json.loads((path / "sample.json").read_text(encoding="utf-8"))
        metadata_sha = hashlib.sha256((path / "sample.json").read_bytes()).hexdigest()
        if metadata["settings"] != first_meta["settings"]:
            raise ValueError(f"Fixed capture settings differ at {path.name}")
        if result_file.exists():
            cached = json.loads(result_file.read_text(encoding="utf-8"))
            if (cached.get("source_fingerprint") == fingerprint
                    and cached.get("sample_metadata_sha256") == metadata_sha):
                check_source(path, metadata)
                if cached["source_sha256"] != [r["sha256"] for r in metadata["frames"]]:
                    raise ValueError(f"Cached observations belong to another RAW burst: {path.name}")
                rows.append(cached)
                continue
        metadata, mean = load_burst(path)
        if metadata["settings"] != first_meta["settings"]:
            raise ValueError(f"Fixed capture settings differ at {path.name}")
        fit = ideal_from_white(mean)
        if fit["valid"].mean() < .99:
            raise ValueError(f"Insufficient stable bright cores at {path.name}")
        centers = fit["ideal"]
        delta = centers - reference
        center = tuple(i//2 for i in centers.shape[:2])
        params = fit["parameters"]
        row = {"sample": path.name, "complete": metadata.get("complete", True),
               "source_fingerprint": fingerprint,
               "sample_metadata_sha256": metadata_sha,
               "source_sha256": [r["sha256"] for r in metadata["frames"]],
               "elapsed_minutes": float(np.mean([r["elapsed_since_stream_start_s"] for r in metadata["frames"]]) / 60),
               "received_at_utc_remote_host": metadata["frames"][0]["received_at_utc"],
               "sensor_temperature_c": metadata["telemetry"].get("DeviceTemperature"),
               "mean_dn": float(mean.mean()),
               "max_raw_at_254_255_fraction": max(r["at_254_255_fraction"] for r in metadata["frames"]),
               "max_raw_at_zero_fraction": max(r["at_zero_fraction"] for r in metadata["frames"]),
               "current_cfa_means": [float(mean[y::2, x::2].mean()) for y, x in ((0, 0), (0, 1), (1, 0), (1, 1))],
               "valid_bright_core_fraction": float(fit["valid"].mean()),
               "grid_center_shift_yx_px": delta[center].tolist(),
               "grid_displacement_p95_px": float(np.percentile(np.linalg.norm(delta, axis=-1), 95)),
               "pitch_x_y_px": [params["x_beta"][1], params["y_beta"][2]],
               "fixed_reference_grid": response(mean, reference, ref_info["parity_means_R_G1_G2_B"]),
               "refitted_grid": response(mean, centers, ref_info["parity_means_R_G1_G2_B"])}
        dump(result_file, row)
        rows.append(row)
        print(json.dumps({"sample": path.name, "elapsed_min": row["elapsed_minutes"],
                          "sensor_c": row["sensor_temperature_c"],
                          "width_uv_px": [row["refitted_grid"][f"fwhm_{k}_px"] for k in ("u", "v")],
                          "grid_shift_yx_px": row["grid_center_shift_yx_px"]}), flush=True)
    summary = {"status": "observations_only_not_independently_reviewed", "run": str(run), "rows": rows,
               "method": "Established affine white grid (per-burst global CFA normalization for localization); fixed first-burst CFA gains for response extraction; central third; float bilinear lattice-direction remap. Both fixed and refitted lattice observers; native RAW, no dark subtraction. FWHM uses half the profile maximum, half-range width uses halfway between profile minimum and maximum.",
               "limits": "Sensor temperature is not mechanical gap temperature. Width/position changes are observer measurements, not a unique causal explanation; the limited subpixel-phase coverage, pixel integration, CFA and interpolation remain relevant. SDK black-level units are not measured dark DN. Remote-host UTC may differ from reference UTC; elapsed monotonic time defines the horizontal axis."}
    dump(out / "observations.json", summary)
    flat = []
    for r in rows:
        flat.append({"sample": r["sample"], "elapsed_min": r["elapsed_minutes"], "sensor_c": r["sensor_temperature_c"],
                     "mean_dn": r["mean_dn"], "shift_y_px": r["grid_center_shift_yx_px"][0],
                     "shift_x_px": r["grid_center_shift_yx_px"][1], "pitch_x_px": r["pitch_x_y_px"][0],
                     "pitch_y_px": r["pitch_x_y_px"][1],
                     **{f"{observer}_{axis}_px": r[observer][f"fwhm_{axis}_px"]
                        for observer in ("fixed_reference_grid", "refitted_grid") for axis in ("u", "v")}})
    if flat:
        with (out / "observations.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
        fig, axes = plt.subplots(3, 2, figsize=(11, 9), constrained_layout=True)
        t = [r["elapsed_min"] for r in flat]
        for ax, (keys, ylabel) in zip(axes.flat, [
            (("sensor_c",), "SDK sensor temperature / C"),
            (("mean_dn",), "Native white mean / DN"),
            (("fixed_reference_grid_u_px", "fixed_reference_grid_v_px"), "FWHM, frozen lattice / px"),
            (("refitted_grid_u_px", "refitted_grid_v_px"), "FWHM, refitted lattice / px"),
            (("shift_y_px", "shift_x_px"), "Lattice center displacement / px"),
            (("pitch_x_px", "pitch_y_px"), "Lattice pitch / px")]):
            for key in keys:
                ax.plot(t, [r[key] for r in flat], ".-", label=key)
            ax.set(xlabel="Minutes since continuous stream start", ylabel=ylabel)
            ax.grid(alpha=.25)
            if len(keys) > 1:
                ax.legend(fontsize=7)
        fig.suptitle("MER3 fixed-aperture white time series: measured observations")
        fig.savefig(out / "observations.png", dpi=160)
        plt.close(fig)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args()
    cv2.setNumThreads(4)
    analyze(args.run)
