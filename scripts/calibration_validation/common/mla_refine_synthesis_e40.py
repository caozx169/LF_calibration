"""Assemble E40 results and independently recalculate saved depth scores.

Reads only completed derived E40/E38 files; writes E40/synthesis. All reported
means are frame means within each source batch, never pooled across cameras.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[3]
ROOT = RUNS_ROOT / 'calibration/20261010_mla_refinement_e40'
OUT = ROOT / "synthesis"
DATASETS = ("20251031", "20251222", "20260524", "20260526", "20260526_2")
NAMES = ("ideal_current", "savedlocal_current", "halo_smooth_current",
         "halo_constrained_current", "fourier_global_current")
LABELS = ("Current", "Saved local", "Rim cubic", "Rim constrained", "Fourier")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No completed results: {path}")
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in r.items()})


def paired(values):
    delta = np.asarray(values, float)
    return dict(frames=len(delta), wins=int((delta < 0).sum()), ties=int((delta == 0).sum()),
                mean_candidate_minus_baseline=float(delta.mean()),
                median_candidate_minus_baseline=float(np.median(delta)),
                nominal_frame_Wilcoxon_p=float(wilcoxon(delta).pvalue) if np.any(delta) else 1.)


def recalculate(dataset, per_frame):
    index = {(r["key"], r["support"], r["comparison_candidate"], r["variant"], r["state"]): r for r in per_frame}
    maximum = 0.; mask_error = 0; count = 0; nframes = 0
    for path in (ROOT / "eval" / dataset / "details").rglob("*.npz"):
        key = path.parent.name + "/" + path.stem
        with np.load(path, allow_pickle=False) as src:
            names = src["variants"].astype(str).tolist()
            states = src["states"].astype(str).tolist()
            if names != list(NAMES) or states != ["curve", "field"]:
                raise AssertionError("Saved candidate/state axes differ")
            z = src["depth_mm"]
            for vi, name in enumerate(names):
                supports = [("all_candidates_common", "", vi, src["all_depth_common_mask"]),
                            ("own_support", "", vi, src["eligible"][vi] & np.all(src["inverse_valid"][vi], axis=0))]
                if vi:
                    supports += [("pairwise_baseline_common", name, v, src["pairwise_depth_mask"][vi]) for v in (0, vi)]
                for support, comparison, v, mask in supports:
                    for si, state in enumerate(states):
                        row = index[key, support, comparison, names[v], state]
                        expected = int(mask.sum())
                        mask_error = max(mask_error, abs(expected - int(row["n_depth_points"])))
                        if expected:
                            value = float(np.mean(abs(src["predicted_depth_mm"][v, si, mask] - z[mask])))
                            maximum = max(maximum, abs(value - float(row["mae_mm"])))
                        elif row["mae_mm"]:
                            raise AssertionError("Zero support must not have a depth score")
                        count += 1
        nframes += 1
    return dict(dataset=dataset, frames=nframes, recalculated_rows=count,
                maximum_depth_MAE_difference_mm=maximum, maximum_depth_mask_count_difference=mask_error)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = load(ROOT / "candidate_manifest.json")
    if [r["dataset"] for r in manifest["datasets"]] != list(DATASETS):
        raise ValueError("Complete five-batch formal manifest required")
    all_results = []; all_paired = []; photos = []; validation = []; coverage = []; kt_results = []; kt_paired = []
    for ds in DATASETS:
        result = load(ROOT / "eval" / ds / "summary.json")
        if result["candidate_names"] != list(NAMES):
            raise AssertionError("Five fixed candidate identities required")
        all_results += result["results"]
        all_paired += result["paired_all_metrics"]
        rows = read_csv(ROOT / "eval" / ds / "per_frame.csv")
        validation.append(recalculate(ds, rows))
        folds = load(ROOT / "eval" / ds / "fit_info.json")["fit_rows"]
        if len(folds) != 50 or any(set(r["train_keys"]) & set(r["test_keys"]) or r["natural_frames_used_in_fit"] for r in folds):
            raise AssertionError("Train-only checker five-fold fit contract violated")
        raw = read_csv(ROOT / "eval" / ds / "photo_diagnostics.csv")
        for kind in ("checker", "real"):
            for name in NAMES:
                chosen = [r for r in raw if r["support"] == "all_candidates_common" and r["set_type"] == kind and r["variant"] == name]
                row = dict(dataset=ds, set_type=kind, variant=name, frames=len(chosen),
                           photo_points=sum(int(r["photo_points"]) for r in chosen))
                for metric in ("photo_l1", "photo_affine_l1", "photo_ncc", "source_patch_std_mean", "target_patch_std_mean"):
                    values = [float(r[metric]) for r in chosen if r.get(metric)]
                    row[metric] = float(np.mean(values)) if values else None
                photos.append(row)
        raw_coverage = read_csv(ROOT / "eval" / ds / "coverage.csv")
        for kind in ("checker", "real"):
            for name in NAMES:
                chosen = [r for r in raw_coverage if r["set_type"] == kind and r["variant"] == name and r["state"] == "curve"]
                coverage.append(dict(dataset=ds, set_type=kind, variant=name, frames=len(chosen),
                    **{metric: sum(int(r[metric]) for r in chosen) for metric in
                       ("requested_points", "input_eligible_points", "center_transport_failures", "center_corner_failures")},
                    high_clip_fraction_frame_mean=float(np.mean([float(r["high_clip_fraction"]) for r in chosen]))))
        kt = load(ROOT / "eval/intrinsic" / ds / "summary.json")
        if kt["status"] != "complete" or kt["failures"]:
            raise ValueError("Unfinished K/T refit must not be hidden")
        kt_results += [dict(dataset=ds, **r) for r in kt["results"]]
        raw_kt = load(ROOT / "eval/intrinsic" / ds / "per_frame.json")
        for name in NAMES[1:]:
            selected = [r for r in raw_kt if r["calibration_condition"] == "trainfold_refit" and r["protocol"] == "common_support"]
            base = {r["key"]: r for r in selected if r["variant"] == NAMES[0]}
            target = {r["key"]: r for r in selected if r["variant"] == name}
            for metric in ("z_mae_mm", "pnp_reprojection_rms_px", "sl_to_lf_reprojection_rms_px"):
                keys = sorted(k for k in set(base) & set(target) if base[k].get(metric) is not None and target[k].get(metric) is not None)
                kt_paired.append(dict(dataset=ds, variant=name, metric=metric,
                                     **paired([target[k][metric] - base[k][metric] for k in keys])))
    counts = dict(frames=sum(r["frames"] for r in validation), checker_frames=sum(r["frames"] for r in coverage if r["variant"] == NAMES[0] and r["set_type"] == "checker"),
                  real_frames=sum(r["frames"] for r in coverage if r["variant"] == NAMES[0] and r["set_type"] == "real"))
    passed = counts == dict(frames=389, checker_frames=142, real_frames=247) and all(r["maximum_depth_MAE_difference_mm"] == 0 and r["maximum_depth_mask_count_difference"] == 0 for r in validation)
    dump(OUT / "validation.json", dict(passed=passed, counts=counts, batches=validation,
                                      no_scene_fit_verified=True, per_candidate_checker_fold_states=50))
    write_csv(OUT / "geometry_all_supports.csv", all_results)
    write_csv(OUT / "paired_all_metrics.csv", all_paired)
    write_csv(OUT / "photo_common.csv", photos)
    write_csv(OUT / "coverage.csv", coverage)
    write_csv(OUT / "kt_all_supports.csv", kt_results)
    write_csv(OUT / "kt_paired.csv", kt_paired)
    dump(OUT / "summary.json", dict(counts=counts, results=all_results, paired=all_paired, photo=photos, coverage=coverage, intrinsic=kt_results, intrinsic_paired=kt_paired,
                                   statistical_scope="Exploratory frame paired, unadjusted multiple comparisons; within-batch means only, inherited-reference conditional"))
    make_figures(all_results, kt_results)
    make_tables(all_results, kt_results, all_paired, coverage)
    if not passed:
        raise AssertionError("E40 score or roster regression failed")
    print(json.dumps(dict(passed=passed, counts=counts, recalculated_rows=sum(r["recalculated_rows"] for r in validation)), indent=2))


def make_figures(results, kt_results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["1031", "1222", "0524", "0526", "0526_2"]
    lookup = {(r["dataset"], r["set_type"], r["variant"], r["state"]): r for r in results if r["support"] == "all_candidates_common"}
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8))
    for row, kind in enumerate(("checker", "real")):
        for col, state in enumerate(("curve", "field")):
            ax = axes[row, col]
            for name, label in zip(NAMES, LABELS):
                values = [lookup[ds, kind, name, state]["mae_mm"] / lookup[ds, kind, NAMES[0], state]["mae_mm"] for ds in DATASETS]
                ax.plot(labels, values, "-o", label=label, markersize=4)
            ax.axhline(1, color="gray", linewidth=.8, linestyle="--")
            ax.set(title=f"{kind} / {state}", ylabel="Depth MAE / current, same points")
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("E40: five fixed MLA grids, core9, train-only curve / identical 2D field")
    fig.tight_layout(rect=[0, 0, 1, .96]); fig.savefig(OUT / "geometry_tradeoffs.png", dpi=150); plt.close(fig)
    klookup = {(r["dataset"], r["variant"]): r for r in kt_results if r["calibration_condition"] == "trainfold_refit" and r["protocol"] == "common_support"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, metric, title in zip(axes, ("frame_mean_Z_MAE_mm", "frame_mean_PnP_reprojection_RMS_px", "frame_mean_SL_reprojection_RMS_px"),
                               ("PnP-SL Z MAE", "PnP reprojection", "SL-to-LF reprojection")):
        for name, label in zip(NAMES, LABELS):
            ax.plot(labels, [klookup[ds, name][metric] / klookup[ds, NAMES[0]][metric] for ds in DATASETS], "-o", label=label, markersize=4)
        ax.axhline(1, color="gray", linewidth=.8, linestyle="--")
        ax.set(title=title, ylabel="Ratio to current, common physical corners")
        ax.tick_params(axis="x", labelrotation=25); ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Train-only radial2 K / rigid T; PnP-SL agreement is not absolute metric truth")
    fig.tight_layout(rect=[0, 0, 1, .93]); fig.savefig(OUT / "intrinsic_tradeoffs.png", dpi=150); plt.close(fig)


def make_tables(results, kt_results, comparisons, coverage):
    titles = ("现役ideal", "存量local", "圆弧三次场", "圆弧受约束场", "全局频谱")
    lines = ["# E40自动表：帧等权、每批各自单位，不能按跨批mm排名", ""]
    lookup = {(r["dataset"], r["set_type"], r["variant"], r["state"]): r for r in results if r["support"] == "all_candidates_common"}
    for kind in ("checker", "real"):
        for state in ("curve", "field"):
            lines += [f"## {kind} / {state}：留出深度 MAE(mm)，五候选共同点", "",
                      "| 批次 | " + " | ".join(titles) + " |", "|---|" + "---:|" * 5]
            for ds in DATASETS:
                lines.append("| " + ds + " | " + " | ".join(f'{lookup[ds, kind, name, state]["mae_mm"]:.3f}' for name in NAMES) + " |")
            lines.append("")
    klookup = {(r["dataset"], r["variant"]): r for r in kt_results if r["calibration_condition"] == "trainfold_refit" and r["protocol"] == "common_support"}
    for metric, title in (("frame_mean_Z_MAE_mm", "重标K/T后的PnP–SL Z MAE(mm)"),
                          ("frame_mean_PnP_reprojection_RMS_px", "重标K/T后的PnP reproj RMS(px)"),
                          ("frame_mean_SL_reprojection_RMS_px", "重标K/T后的SL→LF reproj RMS(px)")):
        lines += ["## " + title, "", "| 批次 | " + " | ".join(titles) + " |", "|---|" + "---:|" * 5]
        for ds in DATASETS:
            lines.append("| " + ds + " | " + " | ".join(f'{klookup[ds, name][metric]:.4f}' for name in NAMES) + " |")
        lines.append("")
    lines += ["## 自身支持：场景8个侧视角全部通过的点数（曲线态资格；逆解另计）", "",
              "| 批次 | " + " | ".join(titles) + " |", "|---|" + "---:|" * 5]
    clookup = {(r["dataset"], r["variant"]): r for r in coverage if r["set_type"] == "real"}
    for ds in DATASETS:
        lines.append("| " + ds + " | " + " | ".join(str(clookup[ds, name]["input_eligible_points"]) for name in NAMES) + " |")
    lines += ["", "详细paired frame效应量与p值见paired_all_metrics.csv；自身/配对共同点见geometry_all_supports.csv。", ""]
    (OUT / "tables.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
