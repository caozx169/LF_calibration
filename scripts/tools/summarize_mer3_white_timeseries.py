"""Audit completed-capture bookkeeping and summarize existing image observations.

No camera access, metric refitting, mechanical-gap estimate or causal attribution.
Tolerance-entry times are retrospective descriptions relative to the final-hour
median; they are not an online readiness test or a universal preheating duration.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(run):
    state = json.loads((run / "capture_manifest.json").read_text(encoding="utf-8"))
    observations = json.loads((run / "analysis/observations.json").read_text(encoding="utf-8"))["rows"]
    samples = [json.loads(line) for line in (run / "samples.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if state["status"] != "complete" or not state["camera_released"] or not state["settings_restored"]:
        raise ValueError("Expected a completed capture with successful camera cleanup")
    if state["restored_settings"] != state["original_settings"]:
        raise ValueError("Restored settings do not match the original snapshot")
    if len(samples) != state["saved_samples"] or len(observations) != len(samples):
        raise ValueError("Capture/sample/observation counts do not match")
    frames, byte_count = [], 0
    for index, (sample, observed) in enumerate(zip(samples, observations)):
        name = f"sample_{index:04d}"
        if sample["sample_index"] != index or observed["sample"] != name or not sample["complete"]:
            raise ValueError("Missing, reordered or partial sample")
        if sample != json.loads((run / name / "sample.json").read_text(encoding="utf-8")):
            raise ValueError(f"Index/metadata mismatch at {name}")
        if sample["settings"] != state["effective_settings"]:
            raise ValueError(f"Settings mismatch at {name}")
        for row in sample["frames"]:
            if (run / row["raw"]).stat().st_size != row["bytes"]:
                raise ValueError(f"Incomplete local RAW: {row['raw']}")
            frames.append(row)
            byte_count += row["bytes"]
    if len(frames) != state["saved_raw_frames"]:
        raise ValueError("Saved-frame count does not match files")
    elapsed = np.array([r["elapsed_minutes"] for r in observations])
    temperature = np.array([r["sensor_temperature_c"] for r in observations])
    tail = elapsed >= elapsed[-1] - 60 - .01
    result = {"status": state["status"], "samples": len(samples), "raw_frames": len(frames),
              "raw_bytes": byte_count, "raw_gib": byte_count / 1024**3,
              "first_last_frame_elapsed_s": [frames[0]["elapsed_since_stream_start_s"], frames[-1]["elapsed_since_stream_start_s"]],
              "incomplete_frames": state["incomplete_frames"], "receive_timeouts": state["receive_timeouts"],
              "max_first_frame_schedule_delay_s": max(s["first_frame_delay_s"] for s in samples),
              "camera_released": state["camera_released"], "settings_restored": state["settings_restored"],
              "max_raw_dn": max(r["max_dn"] for r in frames),
              "max_at_254_255_fraction": max(r["at_254_255_fraction"] for r in frames),
              "max_at_zero_fraction": max(r["at_zero_fraction"] for r in frames),
              "temperature_first_last_min_max_c": [float(temperature[0]), float(temperature[-1]), float(temperature.min()), float(temperature.max())],
              "mean_dn_first_last": [observations[0]["mean_dn"], observations[-1]["mean_dn"]],
              "grid_center_shift_yx_px_last": observations[-1]["grid_center_shift_yx_px"],
              "last_hour_sample_count": int(tail.sum()), "widths": {},
              "criterion_note": "Retrospective: reference is the last-60-minute median in each axis; entry requires both axes in tolerance at every remaining saved time. Time is measured from continuous acquisition start, not power-on."}
    for observer in ("fixed_reference_grid", "refitted_grid"):
        for metric in ("fwhm", "width_at_half_range"):
            W = np.array([[r[observer][f"{metric}_{axis}_px"] for axis in ("u", "v")] for r in observations])
            median = np.median(W[tail], axis=0)
            relative = np.abs(W / median - 1)
            entries = {}
            for tol in (.01, .005, .001):
                good = np.all(relative <= tol, axis=1)
                candidates = [i for i in range(len(good)) if good[i:].all()]
                entries[f"within_{tol*100:g}percent"] = float(elapsed[candidates[0]]) if candidates else None
            result["widths"][observer + "/" + metric] = {
                "first_uv_px": W[0].tolist(), "last_uv_px": W[-1].tolist(),
                "first_to_last_percent_uv": ((W[-1] / W[0] - 1) * 100).tolist(),
                "last_hour_median_uv_px": median.tolist(), "last_hour_range_uv_px": np.ptp(W[tail], axis=0).tolist(),
                "last_hour_range_percent_uv": (np.ptp(W[tail], axis=0) / median * 100).tolist(),
                "retrospective_entry_min": entries}
    path = run / "analysis/completion_summary.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args()
    summarize(args.run)
