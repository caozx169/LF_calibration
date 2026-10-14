"""E41 summaries: distinguish gains from re-calibration and component reuse."""
from __future__ import annotations
import csv
import json
import sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

import scripts.calibration_validation.common.mla_refine_synthesis_e40 as audit
from scripts.calibration_validation.common.mla_components_register_e41 import ROOT, DATASETS, NAMES

OUT = ROOT / "synthesis"
LABELS = ("Current", "NCC/circle replay", "Fourier seeds", "Fourier period + circle",
          "Multi-exposure affine", "Multi-exposure + Fourier")


def paired(values):
    x = np.asarray(values, float)
    return dict(frames=len(x), wins=int((x < 0).sum()), ties=int((x == 0).sum()),
                mean_delta=float(x.mean()), median_delta=float(np.median(x)),
                nominal_frame_Wilcoxon_p=float(wilcoxon(x).pvalue) if np.any(x) else 1.)


def compare_frames(rows, source, target, *, support="all_candidates_common"):
    result = []
    for kind in ("checker", "real"):
        for state in ("curve", "field"):
            chosen = [r for r in rows if r["support"] == support and r["set_type"] == kind and r["state"] == state]
            base = {r["key"]: r for r in chosen if r["variant"] == source}
            new = {r["key"]: r for r in chosen if r["variant"] == target}
            for metric in ("mae_mm", "forward_component_rms_px_per_step", "transverse_rms_px_per_step", "median_view_MAD_px_per_step"):
                keys = sorted(k for k in set(base)&set(new)
                              if base[k].get(metric) not in (None, "") and new[k].get(metric) not in (None, ""))
                if keys:
                    result.append(dict(set_type=kind, state=state, source=source, target=target, metric=metric,
                                       **paired([float(new[k][metric])-float(base[k][metric]) for k in keys])))
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    audit.ROOT, audit.OUT, audit.NAMES = ROOT, OUT, NAMES
    results = []; intrinsic = []; component_paired = []; kt_paired = []; validations = []; photo = []; coverage = []
    all_geometry = []; all_paired = []
    for dataset in DATASETS:
        result = audit.load(ROOT / "eval" / dataset / "summary.json")
        if result["candidate_names"] != list(NAMES):
            raise ValueError("Six declared candidates are not complete")
        results += result["results"]; all_paired += result["paired_all_metrics"]
        rows = audit.read_csv(ROOT / "eval" / dataset / "per_frame.csv")
        all_geometry += rows
        validations.append(audit.recalculate(dataset, rows))
        fits = audit.load(ROOT / "eval" / dataset / "fit_info.json")["fit_rows"]
        if len(fits) != 60 or any(set(r["train_keys"])&set(r["test_keys"]) or r["natural_frames_used_in_fit"] for r in fits):
            raise AssertionError("Train-only common checker fold contract failed")
        for name in NAMES[2:]:
            component_paired += [dict(dataset=dataset, **r) for r in compare_frames(rows, NAMES[1], name)]
        photo += audit.read_csv(ROOT / "eval" / dataset / "photo_diagnostics.csv")
        coverage += audit.read_csv(ROOT / "eval" / dataset / "coverage.csv")
        kt = audit.load(ROOT / "eval/intrinsic" / dataset / "summary.json")
        if kt["status"] != "complete" or kt["failures"]:
            raise ValueError("Incomplete K/T cannot be summarized as complete")
        intrinsic += [dict(dataset=dataset, **r) for r in kt["results"]]
        kt_rows = audit.load(ROOT / "eval/intrinsic" / dataset / "per_frame.json")
        selected = [r for r in kt_rows if r["protocol"] == "common_support" and r["calibration_condition"] == "trainfold_refit"]
        for source in NAMES[:2]:
            base = {r["key"]: r for r in selected if r["variant"] == source}
            for target in NAMES[1:]:
                if target == source:
                    continue
                new = {r["key"]: r for r in selected if r["variant"] == target}
                for metric in ("z_mae_mm", "pnp_reprojection_rms_px", "sl_to_lf_reprojection_rms_px"):
                    keys = sorted(k for k in set(base)&set(new) if base[k].get(metric) is not None and new[k].get(metric) is not None)
                    kt_paired.append(dict(dataset=dataset, source=source, target=target, metric=metric,
                                          **paired([new[k][metric]-base[k][metric] for k in keys])))
    frame_types = {(r["dataset"], r["key"]): r["set_type"] for r in all_geometry}
    counts = dict(frames=len(frame_types),
                  checker_frames=sum(kind == "checker" for kind in frame_types.values()),
                  real_frames=sum(kind == "real" for kind in frame_types.values()))
    independent = audit.load(ROOT / "validation/final_validation.json")
    good = counts == dict(frames=389, checker_frames=142, real_frames=247)
    good &= sum(r["frames"] for r in validations) == counts["frames"]
    good &= all(r["maximum_depth_MAE_difference_mm"] == 0 and r["maximum_depth_mask_count_difference"] == 0 for r in validations)
    good &= independent["status"] == "passed"
    audit.dump(OUT / "validation.json", dict(passed=good, counts=counts, batches=validations, no_scene_fit_verified=True))
    audit.dump(OUT / "summary.json", dict(counts=counts, results=results, intrinsic=intrinsic,
                                         components_vs_recalibration=component_paired, intrinsic_paired=kt_paired,
                                         statistical_scope="Exploratory frame-paired tests, unadjusted multiple comparisons; within-batch frame means; inherited SL-relative reference, not absolute accuracy",
                                         scope="Current savedideal versus sparse currentNCC/circle re-calibration is separate from component gains; no winner selected by tests"))
    audit.write_csv(OUT / "geometry_all_supports.csv", results)
    audit.write_csv(OUT / "components_vs_recalibration.csv", component_paired)
    audit.write_csv(OUT / "paired_vs_current.csv", all_paired)
    audit.write_csv(OUT / "intrinsic_all_supports.csv", intrinsic)
    audit.write_csv(OUT / "intrinsic_paired.csv", kt_paired)
    audit.write_csv(OUT / "photo_per_frame.csv", photo)
    audit.write_csv(OUT / "coverage_per_frame.csv", coverage)
    tables(results, intrinsic)
    plots(results, intrinsic)
    print(json.dumps(dict(passed=good, counts=counts, geometry_rows=len(all_geometry), photo_rows=len(photo), coverage_rows=len(coverage)), indent=2))
    if not good:
        raise AssertionError("Incomplete or inconsistent E41 outputs")


def tables(results, intrinsic):
    titles = ("现役ideal", "现役NCC重标", "频谱初值", "频谱格距＋圆拟合", "多曝光affine", "多曝光＋频谱格距")
    lookup = {(r["dataset"], r["set_type"], r["variant"], r["state"]): r for r in results if r["support"] == "all_candidates_common"}
    lines = ["# E41实际组件组合，帧等权、同一物理点", ""]
    for kind in ("checker", "real"):
        for state in ("curve", "field"):
            lines += [f"## {kind}/{state}：深度MAE(mm)", "", "| 批次 | " + " | ".join(titles) + " |", "|---|" + "---:|"*len(NAMES)]
            for ds in DATASETS:
                lines.append("| " + ds + " | " + " | ".join(f'{lookup[ds, kind, name, state]["mae_mm"]:.4f}' for name in NAMES) + " |")
            lines.append("")
    kt = {(r["dataset"], r["variant"]): r for r in intrinsic if r["protocol"] == "common_support" and r["calibration_condition"] == "trainfold_refit"}
    for metric, title in (("frame_mean_Z_MAE_mm", "PnP–SL Z MAE(mm)"), ("frame_mean_PnP_reprojection_RMS_px", "PnP reproj RMS(px)"), ("frame_mean_SL_reprojection_RMS_px", "SL→LF reproj RMS(px)")):
        lines += ["## " + title, "", "| 批次 | " + " | ".join(titles) + " |", "|---|" + "---:|"*len(NAMES)]
        for ds in DATASETS:
            lines.append("| " + ds + " | " + " | ".join(f'{kt[ds, name][metric]:.4f}' for name in NAMES) + " |")
        lines.append("")
    (OUT / "tables.md").write_text("\n".join(lines), encoding="utf-8")


def plots(results, intrinsic):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lookup = {(r["dataset"], r["set_type"], r["variant"], r["state"]): r for r in results if r["support"] == "all_candidates_common"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for i, kind in enumerate(("checker", "real")):
        for j, state in enumerate(("curve", "field")):
            ax = axes[i, j]
            for name, label in zip(NAMES, LABELS):
                ratio = [lookup[ds, kind, name, state]["mae_mm"]/lookup[ds, kind, NAMES[1], state]["mae_mm"] for ds in DATASETS]
                ax.plot([d[4:] for d in DATASETS], ratio, "-o", label=label, markersize=4)
            ax.axhline(1, linestyle="--", linewidth=.8, color="gray"); ax.grid(alpha=.2)
            ax.set(title=f"{kind}/{state}", ylabel="Depth MAE / NCC-circle re-calibration")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("E41: component gains compared with a matched re-calibration control")
    fig.tight_layout(rect=[0, 0, 1, .96]); fig.savefig(OUT / "component_geometry.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
