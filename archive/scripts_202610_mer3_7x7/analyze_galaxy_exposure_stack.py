"""Pair mean white/dark RAW stacks and run the existing response-slope fit."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import tifffile

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from algorithms.raw_calib import ext_slope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--white", type=Path, required=True)
    parser.add_argument("--dark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    white = json.loads((args.white / "capture_manifest.json").read_text(encoding="utf-8"))
    dark = json.loads((args.dark / "capture_manifest.json").read_text(encoding="utf-8"))
    if white["status"] != "complete" or dark["status"] != "complete":
        raise ValueError("Both captures must be complete")
    if white["serial"] != dark["serial"] or white["gain_db_actual"] != dark["gain_db_actual"]:
        raise ValueError("White and dark camera/gain do not match")
    times = [item["actual_exposure_ms"] for item in white["levels"]]
    if times != [item["actual_exposure_ms"] for item in dark["levels"]]:
        raise ValueError("White and dark exposures do not match")
    if len(list((args.white / "mean").glob("*.tif"))) != len(times) or len(list((args.dark / "mean").glob("*.tif"))) != len(times):
        raise ValueError("Mean TIFF count does not match the capture manifests")
    output = args.output
    signal_dir = output / "dark_subtracted_mean"
    signal_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    cfa = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for exposure, w, d in zip(times, white["levels"], dark["levels"]):
        wpath = args.white / "mean" / Path(w["mean_path"]).name
        dpath = args.dark / "mean" / Path(d["mean_path"]).name
        wmean, dmean = tifffile.imread(wpath), tifffile.imread(dpath)
        if wmean.shape != dmean.shape or wmean.dtype != np.float32 or dmean.dtype != np.float32:
            raise ValueError("White and dark mean shape/dtype mismatch")
        signal = wmean - dmean
        tifffile.imwrite(signal_dir / wpath.name, signal, photometric="minisblack")
        samples.append({"exposure_ms": exposure,
                        "white_cfa_mean_dn": [float(wmean[dy::2, dx::2].mean()) for dy, dx in cfa],
                        "dark_cfa_mean_dn": [float(dmean[dy::2, dx::2].mean()) for dy, dx in cfa],
                        "net_cfa_mean_dn": [float(signal[dy::2, dx::2].mean()) for dy, dx in cfa],
                        "dark_mean_dn": float(dmean.mean()),
                        "dark_all_frames_zero_fraction": float((dmean == 0).mean()),
                        "dark_frame_zero_fraction_mean": float(np.mean([frame["zero_fraction"] for frame in d["frames"]])),
                        "white_max_frame_saturation_fraction": w["max_frame_saturation_fraction"],
                        "white_temporal_sigma_dn_percentiles": w["temporal_sigma_dn_percentiles"],
                        "dark_temporal_sigma_dn_percentiles": d["temporal_sigma_dn_percentiles"]})
    assets = ext_slope.run(signal_dir, output / "response_assets", sat_threshold=250, low_threshold=10)
    slope = tifffile.imread(assets["slope_map"])
    r2 = tifffile.imread(assets["fits_map"])
    valid = np.isfinite(slope) & (slope > 0) & np.isfinite(r2)
    names = ["R", "G on R row", "G on B row", "B"]
    colours = ["red", "green", "limegreen", "blue"]
    responses = np.asarray([item["net_cfa_mean_dn"] for item in samples])
    fits = []
    for index, name in enumerate(names):
        values = responses[:, index]
        beta = np.polyfit(times, values, 1)
        prediction = np.polyval(beta, times)
        fits.append({"cfa": name, "slope_dn_per_ms": float(beta[0]), "intercept_dn": float(beta[1]),
                     "r2": float(1 - np.sum((values - prediction) ** 2) / np.sum((values - values.mean()) ** 2)),
                     "max_residual_over_signal_span_percent": float(np.max(np.abs(values - prediction)) / np.ptp(values) * 100)})
    summary = {"white_folder": str(args.white.resolve()), "dark_folder": str(args.dark.resolve()),
               "gain_db": white["gain_db_actual"], "exposure_ms": times,
               "white_raw_frame_count": white["total_saved_raw_frames"], "dark_raw_frame_count": dark["total_saved_raw_frames"],
               "white_reference_mean_relative_range": white["reference_mean_relative_range"],
               "valid_positive_finite_fit_fraction": float(valid.mean()),
               "pixel_r2_p01_p50_p99": [float(v) for v in np.percentile(r2[valid], [1, 50, 99])],
               "valid_pixel_r2_above_099_fraction": float((r2[valid] > .99).mean()),
               "slope_dn_per_ms_p01_p50_p99": [float(v) for v in np.percentile(slope[valid], [1, 50, 99])],
               "cfa_global_fits": fits, "levels": samples,
               "interpretation": "Exposure response to this foam scene, including illumination and optics; not absolute radiometry or sensor-only PRNU.",
               "bias_map_definition": "Intercept of dark-subtracted white response versus exposure; not an independent sensor black offset.",
               "dark_limit": "8-bit dark RAW is strongly zero-quantized; measured DN variance cannot establish unclipped sensor read noise."}
    (output / "exposure_analysis.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for index, (name, colour) in enumerate(zip(names, colours)):
        axes[0, 0].plot(times, responses[:, index], "o", color=colour, label=name)
        axes[0, 0].plot(times, np.polyval([fits[index]["slope_dn_per_ms"], fits[index]["intercept_dn"]], times), "-", color=colour)
    axes[0, 0].set(xlabel="Exposure (ms)", ylabel="White - dark (DN)", title="CFA mean exposure response, gain 0 dB")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=.3)
    axes[0, 1].hist(r2[valid], bins=np.linspace(.98, 1, 90), log=True, color="steelblue")
    axes[0, 1].set(xlabel="Per-pixel R squared", ylabel="Pixels (log scale)", title=f"Positive finite fits: {valid.mean():.3%}; median R2={summary['pixel_r2_p01_p50_p99'][1]:.6f}")
    reduced = cv2.resize(slope, (600, 600), interpolation=cv2.INTER_AREA)
    plot = axes[1, 0].imshow(reduced, cmap="viridis", vmin=np.percentile(slope[valid], 1), vmax=np.percentile(slope[valid], 99))
    axes[1, 0].set_title("Measured response map: source + optics + sensor")
    axes[1, 0].axis("off")
    fig.colorbar(plot, ax=axes[1, 0], fraction=.046, label="DN / ms")
    axes[1, 1].plot(times, [item["dark_mean_dn"] for item in samples], "o-", color="black")
    axes[1, 1].set(xlabel="Exposure (ms)", ylabel="Dark frame mean (DN)", title="Dark: 8-bit zero quantization limits noise measurement")
    twin = axes[1, 1].twinx()
    twin.plot(times, [item["dark_frame_zero_fraction_mean"] * 100 for item in samples], "s--", color="purple")
    twin.set_ylabel("Zero-valued RAW pixels (%)", color="purple")
    fig.suptitle("MER3 7 x 7 - paired foam white / capped dark exposure stack", fontsize=13)
    fig.tight_layout()
    fig.savefig(output / "exposure_quality.png", dpi=130)
    plt.close(fig)
    print(json.dumps({key: summary[key] for key in ["gain_db", "exposure_ms", "white_raw_frame_count", "dark_raw_frame_count",
                     "white_reference_mean_relative_range", "valid_positive_finite_fit_fraction", "pixel_r2_p01_p50_p99",
                     "valid_pixel_r2_above_099_fraction", "cfa_global_fits"]}))


if __name__ == "__main__":
    main()
