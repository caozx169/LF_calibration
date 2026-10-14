"""E44: fixed White local templates and train-only geometry amplitude profiles.

Reuse the E40 source-bound RAW/observer/evaluation engine. All writes stay in
the separate E44 experiment directory; no production parameter is replaced.
"""
from __future__ import annotations

from configs.contracts import resolve_runtime_path

from configs.contracts import RUNS_ROOT

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

REPO = Path(__file__).resolve().parents[3]
from configs.contracts import load_config, raw_asset_paths
import scripts.calibration_validation.common.mla_refine_eval_e40 as engine
import scripts.calibration_validation.common.mla_refine_synthesis_e40 as audit
from scripts.calibration_validation.common.mla_components_synthesis_e41 import compare_frames, paired

ROOT = RUNS_ROOT / 'calibration/20261010_mla_local_joint_e44'
NAMES = ("ideal_current", "local_half_current", "local_full_current")
DATASETS = engine.DATASETS


def register(root):
    index = engine.load(root / "white/index.json")
    by_source = {r["dataset"]: r for r in index["datasets"]}
    entries = []
    for dataset in DATASETS:
        source = "20251222" if dataset == "20251031" else dataset
        assets = raw_asset_paths(load_config("configs.dataset_" + dataset))
        record = by_source[source]
        candidates = {r["name"]: r for r in record["candidates"]}
        metadata_path = resolve_runtime_path(record["white_metadata_path"])
        metadata = engine.load(metadata_path)
        losses = metadata["white_prior_losses"]
        if [r["name"] for r in losses] != list(NAMES):
            raise ValueError("White prior losses must describe the same three candidates")
        ideal = np.load(assets["mla_centers_ideal"], mmap_mode="r")
        source_ideal = np.load(resolve_runtime_path(record["baseline"]["grid_yx0_path"]), mmap_mode="r")
        if not np.array_equal(ideal, source_ideal):
            raise ValueError("White source and scene lattice identity differ")
        fixed = [dict(name=NAMES[0], alpha=0., grid_yx0_path=str(assets["mla_centers_ideal"]),
                      nan_fill="reject", role="baseline")]
        for name, alpha in zip(NAMES[1:], (.5, 1.)):
            row = candidates[name]
            a = np.load(resolve_runtime_path(row["grid_yx0_path"]), mmap_mode="r")
            if a.shape != ideal.shape or not np.isfinite(a).all():
                raise ValueError("Local candidate must preserve the full finite source index grid")
            fixed.append(dict(row, alpha=alpha, nan_fill="reject", role="candidate"))
        entries.append(dict(dataset=dataset, white_source=source, baseline=NAMES[0],
                            white_metadata_path=str(metadata_path), candidates=fixed))
    manifest = dict(schema="E40_lattice_candidates_v1", experiment="E44", coordinate_order="YX",
                    coordinate_base=0, datasets=entries, scene_scores_used=False,
                    scope="Fixed White-only endpoint5x7 bilinear displacement; alpha0/.5/1; same389 RAW/core9")
    audit.dump(root / "candidate_manifest.json", manifest)
    audit.dump(root / "protocol.json", dict(
        experiment="E44", white_sources=list(by_source), scene_datasets=list(DATASETS),
        candidates=[dict(name=n, alpha=a) for n, a in zip(NAMES, (0., .5, 1.))],
        template="continuous_ncc_circle_current source_valid & valid[0]; same4941 requested cells; fit XY-seed XY with endpoint5x7 bilinear basis; softL1scale.1 rawpx; no extra affine removal",
        white_prior="Mean XY component rho(r/.05rawpx), rho(t)=2*(sqrt(1+t*t)-1), same source support for all alpha; not optical truth",
        fixed_observers="E40 RAW engine: current White floor08, all81 pooledP99.95, current badmask, encodeduint8 core9 cornerSubPix/FB-LK, fixed physical IDs and sourceZ",
        fixed_evaluation="E40 indexmod5; peralpha train-only A/C and full2D8view3x4field; own/all/pairwise support plus inverse/coverage failures",
        intrinsic="Same train-only radial2K/rigidT, 142K/130independentSL frames; stored_public remains a separate historical observer diagnostic",
        joint_profile=dict(protocols=["index5", "depth3", "fov3"], groups="Existing E43 groups_prefit.json, no candidate-driven regrouping",
                           geometric_loss="Training mean XY component rho(r/.3nativepx)", objective="Lgeom + gamma*Lwhite",
                           gammas=[0., .1, 1.], selection="Discrete alpha0/.5/1; perstate/perfold training only; tie selects loweralpha; no test/real point fits",
                           scope="Finite three-amplitude profile, not continuous optimization of every center"),
        identifiability="Training-only SVD projection of actual half-minus-zero observer displacement onto curve and curve+field spaces; test projection uses training coefficients; local model diagnostic only",
        hardware="1031 inherits1222 White with different mirror/scan/flip processing;0319White-only;0524 old small-array install issue;0526/_2 same65MP camera/MLA with configured25/50mm lenses",
        writes="E44 derived files only; no raw/production/remote operation"))
    print(json.dumps(dict(registered=len(entries), candidates=list(NAMES), root=str(root)), ensure_ascii=False))


def synthesis(root):
    out = root / "synthesis"
    out.mkdir(parents=True, exist_ok=True)
    audit.ROOT, audit.OUT, audit.NAMES = root, out, NAMES
    results = []; comparisons = []; intrinsic = []; kt_paired = []
    geometries = []; photos = []; coverage = []; validations = []; fit_count = 0
    for ds in DATASETS:
        s = engine.load(root / "eval" / ds / "summary.json")
        if s["candidate_names"] != list(NAMES):
            raise ValueError("Incomplete candidate outputs")
        rows = audit.read_csv(root / "eval" / ds / "per_frame.csv")
        results += s["results"]; geometries += rows
        validations.append(audit.recalculate(ds, rows))
        fits = engine.load(root / "eval" / ds / "fit_info.json")["fit_rows"]
        fit_count += len(fits)
        if len(fits) != len(NAMES)*5*2 or any(set(r["train_keys"]) & set(r["test_keys"]) or r["natural_frames_used_in_fit"] for r in fits):
            raise AssertionError("Common train-only checker fits differ")
        for name in NAMES[1:]:
            comparisons += [dict(dataset=ds, **r) for r in compare_frames(rows, NAMES[0], name)]
        photos += audit.read_csv(root / "eval" / ds / "photo_diagnostics.csv")
        coverage += audit.read_csv(root / "eval" / ds / "coverage.csv")
        kt = engine.load(root / "eval/intrinsic" / ds / "summary.json")
        if kt["status"] != "complete" or kt["failures"]:
            raise ValueError("Unfinished K/T cannot be summarized as complete")
        intrinsic += [dict(dataset=ds, **r) for r in kt["results"]]
        kr = engine.load(root / "eval/intrinsic" / ds / "per_frame.json")
        selected = [r for r in kr if r["protocol"] == "common_support" and r["calibration_condition"] == "trainfold_refit"]
        base = {r["key"]: r for r in selected if r["variant"] == NAMES[0]}
        for name in NAMES[1:]:
            target = {r["key"]: r for r in selected if r["variant"] == name}
            for metric in ("z_mae_mm", "pnp_reprojection_rms_px", "sl_to_lf_reprojection_rms_px"):
                keys = sorted(k for k in set(base)&set(target) if base[k].get(metric) is not None and target[k].get(metric) is not None)
                kt_paired.append(dict(dataset=ds, target=name, metric=metric,
                                      **paired([target[k][metric]-base[k][metric] for k in keys])))
    unique = {(r["dataset"], r["key"]): r["set_type"] for r in geometries}
    counts = dict(frames=len(unique), checker_frames=sum(v == "checker" for v in unique.values()),
                  real_frames=sum(v == "real" for v in unique.values()), geometry_rows=len(geometries),
                  photo_rows=len(photos), coverage_rows=len(coverage), index5_parameter_rows=fit_count)
    passed = all(r["maximum_depth_MAE_difference_mm"] == 0 and r["maximum_depth_mask_count_difference"] == 0 for r in validations)
    passed &= counts == dict(frames=389, checker_frames=142, real_frames=247, geometry_rows=7780,
                              photo_rows=3890, coverage_rows=2334, index5_parameter_rows=150)
    audit.dump(out / "validation.json", dict(passed=bool(passed), counts=counts, batches=validations))
    motions = motion_descriptors(root)
    audit.write_csv(out / "checker_motion.csv", motions)
    audit.dump(out / "summary.json", dict(counts=counts, results=results, comparisons_vs_current=comparisons,
                                         intrinsic=intrinsic, intrinsic_paired=kt_paired,
                                         checker_motion=motions,
                                         statistical_scope="Frame means and exploratory paired unadjusted tests within source batch; inheritedSL-relative conditional evaluation, not physical truth"))
    for name, rows in (("geometry_all_supports", results), ("fixed_alpha_paired", comparisons),
                       ("intrinsic_all_supports", intrinsic), ("intrinsic_paired", kt_paired),
                       ("photo_per_frame", photos), ("coverage_per_frame", coverage)):
        audit.write_csv(out / (name + ".csv"), rows)
    plots(out, results, intrinsic)
    print(json.dumps(dict(passed=bool(passed), counts=counts), indent=2))
    if not passed:
        raise AssertionError("E44 source/score consistency check failed")


def motion_descriptors(root):
    """Describe actual same-ID view motion without fitting an optical cause."""
    rows = []
    for ds in DATASETS:
        _, _, keys, uv = engine.source_roster(ds)
        center = int(np.flatnonzero(np.all(uv == 0, axis=1))[0])
        sides = np.flatnonzero(np.any(uv != 0, axis=1))
        values = {i: [] for i in (1, 2)}
        requested = 0
        for key in keys:
            with np.load(engine.packet_path(root, ds, key), allow_pickle=False) as p:
                xy = p["corner_xy"].astype(float)
                z = p["corner_depth_mm"]
                mask = p["corner_valid"].all((0, 1)) & np.isfinite(z) & (z > 0) & np.isfinite(xy).all((0, 1, 3))
                requested += len(z)
                for i in (1, 2):
                    values[i].append((xy[i]-xy[0])[:, mask])
        for i, name in enumerate(NAMES[1:], 1):
            m = np.concatenate(values[i], axis=1)
            mean = m.mean(0, keepdims=True)
            j = m[sides]-m[center:center+1]
            total = float(np.sum(m*m))
            rows.append(dict(dataset=ds, variant=name, requested_corners=requested, common_corners=m.shape[1],
                center_motion_component_RMS_native_px=float(np.sqrt(np.mean(m[center]**2))),
                allview_motion_component_RMS_native_px=float(np.sqrt(np.mean(m*m))),
                relative_motion_component_RMS_native_px=float(np.sqrt(np.mean(j*j))),
                common_view_mean_motion_energy_fraction=float(m.shape[0]*np.sum(mean*mean)/total) if total else None,
                scope="Actual finite encoded corner response; common-view mean is descriptive, not a physical angular-origin fit"))
    return rows


def plots(out, results, intrinsic):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lookup = {(r["dataset"], r["set_type"], r["variant"], r["state"]): r for r in results if r["support"] == "all_candidates_common"}
    fig, axes = plt.subplots(2, 5, figsize=(15, 6), sharex=True)
    for j, ds in enumerate(DATASETS):
        for i, kind in enumerate(("checker", "real")):
            ax = axes[i, j]
            for state, style in (("curve", "--o"), ("field", "-s")):
                ax.plot((0, .5, 1), [lookup[ds, kind, n, state]["mae_mm"] for n in NAMES], style, label=state)
            ax.set_title(ds + " / " + kind); ax.grid(alpha=.25)
            ax.set_xlabel("White local template amplitude"); ax.set_ylabel("Frame-mean MAE (mm)")
    axes[0, 0].legend(); fig.tight_layout(); fig.savefig(out / "fixed_alpha_depth.png", dpi=160); plt.close(fig)
    kt = {(r["dataset"], r["variant"]): r for r in intrinsic if r["protocol"] == "common_support" and r["calibration_condition"] == "trainfold_refit"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for ds in DATASETS:
        for ax, metric, label in zip(axes, ("frame_mean_Z_MAE_mm", "frame_mean_PnP_reprojection_RMS_px", "frame_mean_SL_reprojection_RMS_px"),
                                     ("PnP-SL Z MAE (mm)", "PnP reprojection RMS (px)", "SL-to-LF reprojection RMS (px)")):
            ax.plot((0, .5, 1), [kt[ds, n][metric] for n in NAMES], "-o", label=ds)
            ax.set_xlabel("White local template amplitude"); ax.set_ylabel(label); ax.grid(alpha=.25)
    axes[-1].legend(fontsize=7); fig.tight_layout(); fig.savefig(out / "fixed_alpha_KT.png", dpi=160); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("register", "inspect", "anchors", "extract", "evaluate", "intrinsic", "synthesis"), required=True)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--keys", nargs="+"); p.add_argument("--limit", type=int)
    p.add_argument("--set-types", nargs="+", choices=("checker", "real"))
    p.add_argument("--recompute", action="store_true")
    args = p.parse_args(); args.root.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(4); threadpool_limits(1)
    if args.phase == "register":
        register(args.root)
    elif args.phase == "synthesis":
        synthesis(args.root)
    else:
        args.candidate_manifest = args.root / "candidate_manifest.json"
        specs = engine.candidate_specs(args.candidate_manifest, args.datasets)
        getattr(engine, args.phase)(args, specs)


if __name__ == "__main__":
    main()
