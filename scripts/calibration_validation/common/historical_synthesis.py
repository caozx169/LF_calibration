"""Join historical calibration evidence without pooling optical states or observers.

This script only reads experiment outputs and writes a discussion table/figure.
Reference-chain agreement, observer errors and coverage remain separate columns.
Run with the soap conda Python; it does not acquire data or alter calibration assets.
"""

from __future__ import annotations

from configs.contracts import RUNS_ROOT

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO = Path(__file__).resolve().parents[3]
BASE = RUNS_ROOT / 'calibration'
OUT = BASE / "20261009_historical_synthesis"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def select_corner_rows(path: Path):
    return {
        row["dataset"]: row
        for row in read_csv(path)
        if row["protocol"] == "LK_cross13"
        and row["train_ref"] == "pnp"
        and row["eval_ref"] == "pnp"
    }


def write_csv(path: Path, rows: list[dict]):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def model_summary_paths():
    root = BASE / "20261009_history_model_batch"
    return [
        ("loader_saved", root / "summary.json"),
        ("stack_p999", root / "summary_p999.json"),
        ("loader_saved_depth3", root / "depth3/summary.json"),
        ("stack_p999_depth3", root / "depth3_p999/summary.json"),
    ]


def make_table():
    kd = read_json(BASE / "20261009_historical_intrinsic_models/summary.json")
    corner_root = BASE / "20261009_historical_corner_expansion"
    inter = select_corner_rows(corner_root / "family_comparison.csv")
    depth = select_corner_rows(corner_root / "depth_holdout/family_comparison.csv")
    model_columns = {}
    for protocol, path in model_summary_paths():
        if not path.exists():
            continue
        model = read_json(path)
        selected = {}
        for result in model["results"]:
            if result["train_ref"] != "pnp" or result["eval_ref"] != "pnp":
                continue
            selected[result["dataset"]] = {
                f"V6_{protocol}_frames": result["n"],
                f"V6_{protocol}_raw_mae_mm": result["raw_mae"],
                f"V6_{protocol}_dspace_mae_mm": result["dspace_mae"],
                f"V6_{protocol}_common_points": result["common_points"],
                f"V6_{protocol}_requested_points": result["requested_points"],
                f"V6_{protocol}_field_minus_raw_p": result["wilcoxon"],
            }
        model_columns[protocol] = selected
    rows = []
    for entry in kd["datasets"]:
        key = entry["dataset"]
        row = {
            "dataset": key,
            "intrinsic_status": entry["status"],
            "nominal_conflict_or_duplicate_branch": entry.get(
                "nominal_conflict_or_duplicate_branch", False
            ),
            "reference_frames": entry.get("frames", ""),
            "metric_note": "Reference agreement is not observer error or absolute truth",
        }
        if entry["status"] == "complete":
            results = {r["variant"]: r for r in entry["results"]}
            anchor = results["radial2_anchor"]
            row.update(
                reference_chain_mae_mm=anchor["ref_z_mae_mm"],
                reference_chain_slope_mm_per_m=anchor["slope_mm_per_m"],
                pnp_pixel_rms_mean_px=anchor["pnp_rms_px"],
                sl_to_lf_pixel_rms_mean_px=anchor["sl_reproj_rms_px"],
                fx_fold_cv_pct=anchor["fx_fold_cv_pct"],
            )
            for variant in ["pinhole", "radial2_tangent", "radial2_center_pp"]:
                row[f"{variant}_reference_mae_mm"] = results[variant]["ref_z_mae_mm"]
        for scheme, source in [("interleaved5", inter), ("depth3", depth)]:
            match = source.get(key)
            if match is None:
                continue
            for old, new in [
                ("n_frames", "frames"),
                ("raw_frame_equal_mae", "raw_mae_mm"),
                ("field_frame_equal_mae", "field_mae_mm"),
                ("field_wilcoxon_p", "paired_wilcoxon_p"),
                ("field_wins", "improved_frames"),
                ("field_worst_regression_mm", "worst_frame_regression_mm"),
                ("stability_r", "split_half_r"),
                ("tracking_mean_fraction", "tracking_fraction"),
            ]:
                if old in match:
                    row[f"LK13_{scheme}_{new}"] = match[old]
        for values in model_columns.values():
            row.update(values.get(key, {}))
        rows.append(row)
    return rows, kd, inter, depth


def make_figure(inter, depth, sessions):
    keys = [
        key
        for key, row in inter.items()
        if row["nominal_scale_diagnostic"].lower() == "false"
    ]
    keys.sort()
    fig, axes = plt.subplots(
        1, 3, figsize=(15, 8.8), gridspec_kw={"width_ratios": [1.4, 1.4, 1]}
    )
    y = np.arange(len(keys))
    for axis, source, title in [
        (axes[0], inter, "Same-session interleaved holdout"),
        (axes[1], depth, "Depth-group holdout"),
    ]:
        values = [
            100 * (float(source[k]["field_frame_equal_mae"]) /
                   float(source[k]["raw_frame_equal_mae"]) - 1)
            for k in keys
        ]
        significant = [float(source[k]["field_wilcoxon_p"]) < 0.05 for k in keys]
        colors = ["#a4a9ad" if not sig else ("#247b93" if value < 0 else "#cc6147")
                  for value, sig in zip(values, significant)]
        axis.barh(y, values, color=colors, height=0.68)
        axis.axvline(0, color="#555555", linewidth=0.8)
        axis.set_yticks(y, keys if axis is axes[0] else [])
        axis.invert_yaxis()
        axis.set_xlim(-100, max(30, max(values) + 8))
        axis.set_title(title, fontsize=11)
        axis.set_xlabel("Change in frame-equal Z MAE (%)")
        axis.grid(axis="x", alpha=0.18)
        for yi, value, sig in zip(y, values, significant):
            axis.text(value - 1.5 if value < 0 else value + 1.5, yi,
                      f"{value:+.0f}%" + (" ns" if not sig else ""),
                      ha="right" if value < 0 else "left",
                      va="center", fontsize=8)
    ys = np.arange(len(sessions))
    axes[2].barh(ys - 0.18, [s["raw_mae"] for s in sessions], height=0.34,
                 color="#8b9299", label="Raw")
    axes[2].barh(ys + 0.18, [s["field_mae"] for s in sessions], height=0.34,
                 color="#247b93", label="Output field")
    axes[2].set_yticks(ys, [s["session"].replace("ubuntu_", "") for s in sessions])
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Z MAE against train-fold PnP (mm)")
    axes[2].set_title("Ubuntu: 5 retained-session rosters", fontsize=11)
    axes[2].legend(frameon=False)
    axes[2].grid(axis="x", alpha=0.18)
    fig.suptitle("Spatial calibration: historical benefit and held-out implementation diagnostics",
                 fontsize=14)
    fig.text(0.01, 0.012,
             "Left/middle: LK13, PnP/PnP, 17 non-conflict batches; 3 scale-conflict batches excluded from this figure.\n"
             "Gray/ns: paired frame-level p >= .05 (exploratory, no multiplicity adjustment). "
             "Right: conditional retained-roster holdout; PnP is not metric truth. "
             "No scores pooled across batches.\n"
             "0319/0524: legacy small-sensor setup and estimator diagnostics; not evidence against spatial calibration.", fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(OUT / "historical_field_scope.png", dpi=170)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, kd, inter, depth = make_table()
    deploy = read_json(BASE / "20261009_deploy_history_validation/summary.json")
    write_csv(OUT / "historical_measurement_table.csv", rows)
    make_figure(inter, depth, deploy["sessions"])
    main_keys = [k for k, r in inter.items()
                 if r["nominal_scale_diagnostic"].lower() == "false"]
    summary = {
        "date": "2026-10-09",
        "reference_model_entries": len(rows),
        "reference_refit_entries": sum(r["intrinsic_status"] == "complete" for r in rows),
        "reference_stored_K_entries": sum(r["intrinsic_status"] == "stored_K_only" for r in rows),
        "observer_batches": len(inter),
        "observer_frames": sum(int(r["n_frames"]) for r in inter.values()),
        "main_observer_batches": len(main_keys),
        "main_observer_frames": sum(int(inter[k]["n_frames"]) for k in main_keys),
        "LK13_interleaved_mean_improvement_batches": sum(
            float(inter[k]["field_mean_delta"]) < 0 for k in main_keys),
        "LK13_depth_holdout_mean_improvement_batches": sum(
            float(depth[k]["field_mean_delta"]) < 0 for k in main_keys),
        "LK13_interleaved_nominal_p_lt_005_improvement_batches": sum(
            float(inter[k]["field_mean_delta"]) < 0
            and float(inter[k]["field_wilcoxon_p"]) < 0.05 for k in main_keys),
        "LK13_depth_holdout_nominal_p_lt_005_improvement_batches": sum(
            float(depth[k]["field_mean_delta"]) < 0
            and float(depth[k]["field_wilcoxon_p"]) < 0.05 for k in main_keys),
        "Ubuntu_session_count": len(deploy["sessions"]),
        "Ubuntu_conditional_frame_count": sum(s["n"] for s in deploy["sessions"]),
        "reference_baseline_anchor_max_abs_diff": kd["max_baseline_reconstruction_abs_difference"],
        "unit_of_replication": "batches and selected frame rosters; not independent hardware or certified boards",
        "scope_note": "This join adds no fit, no scoring mask and no cross-family aggregate error score.",
    }
    for protocol, path in model_summary_paths():
        if path.exists():
            summary[f"V6_{protocol}_counts"] = read_json(path)["counts"]
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
