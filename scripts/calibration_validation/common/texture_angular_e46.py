"""E46: ordinary/mixed texture plus geometry with a coupled angular field.

Read E38's source-bound prefield images, MAT corner packet and independent LK
observations. Unlike E45's encoded observer, these are the original E38 domains.
Only the new angular parameterization/objective is compared; K/T/Z stay fixed.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT

import argparse
import gc
from pathlib import Path
import sys
import time

import numpy as np
import torch
from scipy.stats import wilcoxon
from threadpoolctl import threadpool_limits

REPO = Path(__file__).resolve().parents[3]
import scripts.calibration_validation.common.mla_refine_eval_e40 as engine
import scripts.calibration_validation.common.texture_sl_corner_bridge as bridge
from algorithms.robust_linear import fast_robust_linear
from scripts.calibration_validation.common.angular_field_e45 import fit_angular_field
from scripts.calibration_validation.common.natural_texture_experiment import prepare_data, score_photo, save_fits, load_fits
from scripts.calibration_validation.common.natural_texture_joint import solve_joint, _synthetic_inputs
from scripts.calibration_validation.common.flatfield_scene_e39 import dump, write_csv

ROOT = RUNS_ROOT / 'calibration/20261011_texture_angular_e46'
SOURCE = RUNS_ROOT / 'calibration/20261009_natural_texture_e38'
METHODS = ("curve_only", "free_corner", "linear_corner", "free_geometry", "free_joint5",
           "free_joint005", "linear_geometry", "linear_joint5", "linear_joint005")
OPTIMIZERS = {
    "free_geometry": ("free_corner", 5., 0.),
    "free_joint5": ("free_corner", 5., 1.),
    "free_joint005": ("free_corner", .05, 1.),
    "linear_geometry": ("linear_corner", 5., 0.),
    "linear_joint5": ("linear_corner", 5., 1.),
    "linear_joint005": ("linear_corner", .05, 1.),
}
CONTRASTS = (("free_corner", "linear_corner"), ("free_geometry", "linear_geometry"),
             ("free_joint5", "linear_joint5"), ("free_joint005", "linear_joint005"),
             ("free_geometry", "free_joint5"), ("free_geometry", "free_joint005"),
             ("linear_geometry", "linear_joint5"), ("linear_geometry", "linear_joint005"))


def eligible(packet):
    h, w = packet["image_shape_hw"]
    c, s, z = packet["center_xy"], packet["side_xy"], packet["depth_mm"]
    ci = np.isfinite(c).all(-1) & (c[:, 0] >= 0) & (c[:, 0] <= w-1) & (c[:, 1] >= 0) & (c[:, 1] <= h-1)
    si = np.isfinite(s).all(-1) & (s[..., 0] >= 0) & (s[..., 0] <= w-1) & (s[..., 1] >= 0) & (s[..., 1] <= h-1)
    return np.all(packet["valid"] & si, 0) & ci & np.isfinite(z) & (z > 0)


def source_data(dataset):
    manifest = engine.load(SOURCE / "inputs/manifest.json")
    with np.load(SOURCE / "inputs" / dataset / "corner_packet.npz", allow_pickle=False) as a:
        packet = {k: a[k].copy() for k in a.files}
    side = np.any(packet["uv_vu"] != 0, axis=1)
    packet["side_xy"] = packet["side_xy"][side]
    packet["valid"] = packet["valid"][side]
    packet["uv_vu"] = packet["uv_vu"][side]
    bound = set(packet["frame_keys"].astype(str))
    frames = [f for f in manifest["frames"] if f["dataset"] == dataset and f.get("eligible", True)
              and (f["set_type"] == "real" or f["key"] in bound)]
    frames.sort(key=lambda f: (f["set"], int(f["key"].rsplit("/", 1)[-1])))
    stale = [f["key"] for f in frames if not f.get("public_depth_freshness_pass", False)
             and not f.get("depth_status", "").startswith("refreshed")]
    if stale:
        raise ValueError(f"No new projection refresh in E46; source status unresolved: {stale}")
    if {f["key"] for f in frames if f["set_type"] == "checker"} != bound:
        raise ValueError("Bound checker source roster differs from E38")
    keys = packet["frame_keys"].astype(str).tolist()
    key_fold = {k: i % 5 for i, k in enumerate(keys)}
    real_fold = {}
    for group in sorted({f["set"] for f in frames if f["set_type"] == "real"}):
        for i, f in enumerate(f for f in frames if f["set_type"] == "real" and f["set"] == group):
            real_fold[f["key"]] = i % 5
    return packet, frames, keys, key_fold, real_fold


def record_packet(dataset, frame, packet, keys):
    if frame["set_type"] == "checker":
        mask = packet["corner_frame_index"] == keys.index(frame["key"])
        result = dict(center_xy=packet["center_xy"][mask], side_xy=packet["side_xy"][:, mask],
                      valid=packet["valid"][:, mask], depth_mm=packet["depth_mm"][mask],
                      physical_index=packet["corner_index"][mask], uv_vu=packet["uv_vu"],
                      image_shape_hw=packet["image_shape_hw"])
    else:
        path = SOURCE / "tracker/packets" / dataset / frame["set"] / (frame["key"].rsplit("/", 1)[-1]+".npz")
        with np.load(path, allow_pickle=False) as a:
            result = {k: a[k].copy() for k in ("center_xy", "side_xy", "valid", "depth_mm", "uv_vu", "image_shape_hw")}
        result["physical_index"] = np.arange(len(result["depth_mm"]), dtype=int)
    if not np.array_equal(result["uv_vu"], packet["uv_vu"]) or not np.array_equal(result["image_shape_hw"], packet["image_shape_hw"]):
        raise ValueError("Tracker/corner UV or image domain differs")
    return result


def score_record(dataset, fold, frame, packet, fits, out):
    mask = eligible(packet)
    values = {name: engine.geometry(packet, fits[name]) for name in METHODS}
    inv = np.stack([values[n]["inverse_valid"] for n in METHODS])
    common = mask & inv.all(0)
    rows, coverage = [], []
    for i, name in enumerate(METHODS):
        own = mask & inv[i]
        value = values[name]
        for support, dm in (("own_support", own), ("all_methods_common", common)):
            metrics = engine.score_geometry(value, packet["depth_mm"], mask, dm)
            dz = value["predicted_depth_mm"][dm]-packet["depth_mm"][dm]
            rows.append(dict(dataset=dataset, fold=fold, key=frame["key"], set_type=frame["set_type"],
                method=name, support=support, A=fits[name]["A"], C=fits[name]["C"],
                positive_prediction_max_mm=float(np.max(value["predicted_depth_mm"][dm])) if dm.any() else None,
                depth_error_p95_mm=float(np.percentile(abs(dz), 95)) if len(dz) else None, **metrics))
        coverage.append(dict(dataset=dataset, fold=fold, key=frame["key"], set_type=frame["set_type"], method=name,
            requested_points=len(mask), input_eligible_points=int(mask.sum()), own_positive_inverse_points=int(own.sum()),
            all_methods_common_positive_inverse_points=int(common.sum()), inverse_failures=int(np.sum(mask & ~inv[i]))))
    dest = out / dataset / "details" / frame["set"] / (frame["key"].rsplit("/", 1)[-1]+".npz")
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, physical_index=packet["physical_index"], reference_Z_mm=packet["depth_mm"],
        center_xy=packet["center_xy"], side_xy=packet["side_xy"], valid=packet["valid"],
        uv_vu=packet["uv_vu"], image_shape_hw=packet["image_shape_hw"], methods=np.array(METHODS),
        eligible_mask=mask, inverse_valid=inv, all_positive_inverse_mask=common,
        predicted_depth_mm=np.stack([values[n]["predicted_depth_mm"] for n in METHODS]),
        D_per_view=np.stack([values[n]["D_per_view"] for n in METHODS]), fold=np.array(fold))
    return rows, coverage


def solve_dataset(args, dataset):
    out = args.out
    packet, frames, keys, key_fold, real_fold = source_data(dataset)
    data = prepare_data(frames, args.device, points_per_cell=96, seed=38,
        image_store_path=out/dataset/"source_images.fp32" if args.device == "cpu" else None)
    # prepare_data's per-image tensors have been stacked and released. Free
    # their allocator cache before the additional training-image selection.
    if args.device == "cuda":
        torch.cuda.empty_cache()
    if not np.array_equal(data["uv"].cpu().numpy()[:, ::-1], packet["uv_vu"]):
        raise ValueError("Photo/corner angular order differs")
    common = eligible(packet)
    ids = packet["corner_frame_index"]
    rows, photo, coverage, info = [], [], [], []
    start = time.time()
    for fold in args.folds:
        train = np.array([key_fold[keys[int(i)]] != fold for i in ids]) & common
        train_photo = [i for i, f in enumerate(frames) if (key_fold[f["key"]] if f["set_type"] == "checker" else real_fold[f["key"]]) != fold]
        test_photo = [i for i, f in enumerate(frames) if (key_fold[f["key"]] if f["set_type"] == "checker" else real_fold[f["key"]]) == fold]
        train_keys = [keys[i] for i in np.unique(ids[train])]
        test_keys = [k for k in keys if key_fold[k] == fold]
        folder = out / dataset / f"fold{fold}"; folder.mkdir(parents=True, exist_ok=True)
        fit_path = folder / "fits.npz"
        if fit_path.exists() and not args.recompute:
            fits = load_fits(fit_path, packet)
            metadata = engine.load(folder / "fit_info.json")
        else:
            curve = bridge.fit_global_curve(packet, train)
            independent = bridge.fit_corner_calibration(packet, train, grid_hw=(3, 4), field_mode="vector")
            linear = fit_angular_field(packet, train, "angular_linear")
            fits = dict(curve_only=dict(curve, field=np.zeros_like(independent["field"])),
                        free_corner=independent, linear_corner=linear)
            traces = {}
            for name, (initial, gw, pw) in OPTIMIZERS.items():
                phi = data["uv"].detach().cpu().numpy() if name.startswith("linear_") else None
                fit = solve_joint(data, train_photo, packet, train, fits[initial], geometry_weight=gw,
                    photo_weight=pw, iterations=180, angular_basis=phi, geometry_backend=args.geometry_backend,
                    progress_callback=lambda row, method=name: print("E46 progress", dataset, fold, method,
                        row["iteration"], "objective", f"{row['objective']:.7g}",
                        "elapsed", round(time.time()-start, 1), flush=True))
                fits[name] = fit
                traces[name] = {k: fit[k] for k in ("trace", "training_objective", "best_iteration", "protocol", "final_training_query_coverage")}
                print("E46 solved", dataset, fold, name, "elapsed", round(time.time()-start, 1), flush=True)
            metadata = dict(dataset=dataset, fold=fold, train_corner_keys=train_keys, test_corner_keys=test_keys,
                train_photo_keys=[frames[i]["key"] for i in train_photo], test_photo_keys=[frames[i]["key"] for i in test_photo],
                train_common_corner_points=int(train.sum()), all_common_corner_points=int(common.sum()),
                photo_points_per_cell=96, photo_sampling_seed=38, source_observer="E38 original MAT corners and independent image-LK; not E45 encoded corners",
                traces=traces, source_geometry="Existing E38 archived K/T and projectedSL Z, fixed",
                methods=list(METHODS), angular_phi_xy=data["uv"].cpu().numpy())
            save_fits(fit_path, fits); dump(folder / "fit_info.json", metadata)
            np.savez_compressed(folder / "training_support.npz", train_corner_mask=train,
                common_corner_mask=common, corner_frame_index=ids, frame_keys=np.array(keys),
                train_photo_indices=np.array(train_photo), test_photo_indices=np.array(test_photo),
                angular_basis_xy=data["uv"].cpu().numpy())
        if set(fits) != set(METHODS):
            raise ValueError("Incomplete fit set cannot be silently resumed")
        info.append(metadata)
        for name in METHODS:
            scores = score_photo(data, fits[name])
            for i in test_photo:
                f = frames[i]
                photo.append(dict(dataset=dataset, fold=fold, key=f["key"], set_type=f["set_type"], method=name,
                    points=data["records"][i]["n"], **{k: float(v[i]) for k, v in scores.items()}))
        for i in test_photo:
            f = frames[i]
            r, c = score_record(dataset, fold, f, record_packet(dataset, f, packet, keys), fits, out)
            rows += r; coverage += c
        print("E46 completed", dataset, "fold", fold, "elapsed", round(time.time()-start, 1), flush=True)
    write_csv(out / dataset / "per_frame.csv", rows); write_csv(out / dataset / "photo_per_frame.csv", photo)
    write_csv(out / dataset / "coverage.csv", coverage); dump(out / dataset / "fit_metadata.json", info)
    del data; gc.collect()
    if args.device == "cuda":
        torch.cuda.empty_cache()


def summarize(out, datasets):
    import csv
    def read(path):
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    results, comparisons, photo, validation = [], [], [], []
    backend_counts = {}
    for ds in datasets:
        rows = read(out / ds / "per_frame.csv")
        ph = read(out / ds / "photo_per_frame.csv")
        cov = read(out / ds / "coverage.csv")
        models = engine.load(out / ds / "fit_metadata.json")
        for fold_model in models:
            for trace in fold_model["traces"].values():
                backend = trace["protocol"].get("geometry_backend", "frame_loop")
                backend_counts[backend] = backend_counts.get(backend, 0)+1
        index = {(r["key"], r["method"], r["support"]): r for r in rows}
        max_error = 0.; count_error = 0; checked = 0; packets = 0
        for p in (out / ds / "details").rglob("*.npz"):
            key = p.parent.name+"/"+p.stem
            with np.load(p, allow_pickle=False) as a:
                mask = a["eligible_mask"]
                expected = mask & a["inverse_valid"].all(0)
                count_error += int(not np.array_equal(expected, a["all_positive_inverse_mask"]))
                for i, n in enumerate(METHODS):
                    for support, m in (("own_support", mask & a["inverse_valid"][i]), ("all_methods_common", expected)):
                        row = index[key, n, support]
                        count_error += int(int(row["n_depth_points"]) != int(m.sum()))
                        if m.any():
                            dz = a["predicted_depth_mm"][i, m]-a["reference_Z_mm"][m]
                            max_error = max(max_error, abs(float(np.mean(abs(dz)))-float(row["mae_mm"])),
                                            abs(float(np.mean(dz))-float(row["bias_mm"])))
                        checked += 1
            packets += 1
        overlaps = sum(bool(set(r["train_corner_keys"]) & set(r["test_corner_keys"])) or bool(set(r["train_photo_keys"]) & set(r["test_photo_keys"])) for r in models)
        validation.append(dict(dataset=ds, frames=packets, metric_rows_checked=checked, maximum_MAE_bias_difference_mm=max_error,
            mask_count_errors=count_error, train_test_overlaps=overlaps, fold_models=len(models)))
        for kind in ("checker", "real"):
            rr = [r for r in rows if r["set_type"] == kind and r["support"] == "all_methods_common"]
            for n in METHODS:
                selected = [r for r in rr if r["method"] == n]
                pp = [r for r in ph if r["method"] == n and r["set_type"] == kind]
                cc = [r for r in cov if r["method"] == n and r["set_type"] == kind]
                valid_depth_frames = [r for r in selected if r["mae_mm"] != ""]
                result = dict(dataset=ds, set_type=kind, method=n, frames=len(selected),
                    scored_depth_frames=len(valid_depth_frames), zero_scored_frame_keys=[r["key"] for r in selected if r["mae_mm"]==""],
                    depth_points=sum(int(r["n_depth_points"]) for r in selected),
                    coverage={key:sum(int(r[key]) for r in cc) for key in ("requested_points", "input_eligible_points",
                        "own_positive_inverse_points", "all_methods_common_positive_inverse_points", "inverse_failures")},
                    maximum_own_positive_prediction_mm=max((float(r["positive_prediction_max_mm"]) for r in rows
                        if r["set_type"]==kind and r["method"]==n and r["support"]=="own_support" and r["positive_prediction_max_mm"]!=""), default=None))
                for metric in ("mae_mm", "bias_mm", "forward_component_rms_native_px", "forward_component_rms_px_per_step", "transverse_rms_px_per_step", "median_view_MAD_px_per_step"):
                    vals = [float(r[metric]) for r in selected if r[metric] != ""]
                    result[metric] = float(np.mean(vals)) if vals else None
                for metric in ("affine_l1", "raw_l1", "ncc", "query_coverage"):
                    result["photo_"+metric] = float(np.mean([float(r[metric]) for r in pp])) if pp else None
                results.append(result)
            for source, target in CONTRASTS:
                base = {r["key"]: r for r in rr if r["method"] == source}
                new = {r["key"]: r for r in rr if r["method"] == target}
                for metric in ("mae_mm", "forward_component_rms_px_per_step", "transverse_rms_px_per_step", "median_view_MAD_px_per_step"):
                    keys = sorted(k for k in set(base)&set(new) if base[k][metric] != "" and new[k][metric] != "")
                    delta = np.array([float(new[k][metric])-float(base[k][metric]) for k in keys])
                    comparisons.append(dict(dataset=ds, set_type=kind, source=source, target=target, metric=metric,
                        frames=len(keys), wins=int(np.sum(delta < 0)), ties=int(np.sum(delta == 0)),
                        mean_delta=float(np.mean(delta)), median_delta=float(np.median(delta)),
                        nominal_frame_Wilcoxon_p=float(wilcoxon(delta).pvalue) if np.any(delta) else 1.))
                base_photo = {r["key"]: r for r in ph if r["method"] == source and r["set_type"] == kind}
                new_photo = {r["key"]: r for r in ph if r["method"] == target and r["set_type"] == kind}
                for metric in ("affine_l1", "raw_l1", "ncc", "query_coverage"):
                    photo_keys = sorted(set(base_photo) & set(new_photo))
                    delta = np.array([float(new_photo[k][metric])-float(base_photo[k][metric]) for k in photo_keys])
                    improvements = delta > 0 if metric in ("ncc", "query_coverage") else delta < 0
                    photo.append(dict(dataset=ds, set_type=kind, source=source, target=target, metric=metric,
                        frames=len(photo_keys), wins=int(improvements.sum()), ties=int(np.sum(delta == 0)),
                        mean_delta=float(np.mean(delta)), median_delta=float(np.median(delta)),
                        nominal_frame_Wilcoxon_p=float(wilcoxon(delta).pvalue) if np.any(delta) else 1.))
    status = all(r["maximum_MAE_bias_difference_mm"] == 0 and r["mask_count_errors"] == 0 and r["train_test_overlaps"] == 0 for r in validation)
    dump(out / "summary.json", dict(datasets=datasets, results=results, comparisons=comparisons, photo_comparisons=photo,
        geometry_backend_counts=backend_counts,
        counts=dict(frames=sum(r["frames"] for r in validation), frame_metric_rows=sum(r["metric_rows_checked"] for r in validation),
                    split_models=sum(r["fold_models"] for r in validation),
                    saved_method_fits=len(METHODS)*sum(r["fold_models"] for r in validation),
                    torch_optimizations=len(OPTIMIZERS)*sum(r["fold_models"] for r in validation)),
        statistical_scope="Unadjusted exploratory paired source-frame comparisons; original frozen E38 reference, no physical truth certification"))
    dump(out / "validation.json", dict(status="passed" if status else "failed", datasets=validation))
    write_csv(out / "all_results.csv", results); write_csv(out / "paired.csv", comparisons)
    write_csv(out / "paired_photo.csv", photo)
    if not status:
        raise AssertionError("E46 saved metric/coverage verification failed")
    plot_results(out, datasets, results)


def plot_results(out, datasets, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, TwoSlopeNorm
    lookup = {(r["dataset"], r["set_type"], r["method"]): r for r in results}
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.7), layout="constrained")
    labels = [d.replace("2026", "").replace("2025", "") for d in datasets]
    for ax, kind in zip(axes[:2], ("checker", "real")):
        values = np.array([[lookup[d, kind, m]["mae_mm"] for d in datasets] for m in METHODS])
        im = ax.imshow(values, cmap="viridis_r", norm=LogNorm(vmin=max(.1, values.min()), vmax=values.max()), aspect="auto")
        ax.set(title=("Checker" if kind == "checker" else "Ordinary/mixed scenes")+" MAE (mm)",
               xticks=range(len(datasets)), xticklabels=labels, yticks=range(len(METHODS)), yticklabels=METHODS)
        for iy, ix in np.ndindex(values.shape):
            ax.text(ix, iy, f"{values[iy, ix]:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if im.norm(values[iy, ix])>.6 else "black")
        fig.colorbar(im, ax=ax, shrink=.7)
    values = np.array([[100*(lookup[d, "real", m]["photo_affine_l1"]/lookup[d, "real", "free_geometry"]["photo_affine_l1"]-1)
                        for d in datasets] for m in METHODS])
    limit = max(1., float(abs(values).max()))
    im = axes[2].imshow(values, cmap="coolwarm", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), aspect="auto")
    axes[2].set(title="Scene affine L1 vs free geometry (%)", xticks=range(len(datasets)), xticklabels=labels,
                yticks=range(len(METHODS)), yticklabels=METHODS)
    for iy, ix in np.ndindex(values.shape):
        axes[2].text(ix, iy, f"{values[iy, ix]:+.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=axes[2], shrink=.7)
    fig.suptitle("E46: original MAT / image-LK observer, frozen reference; source-frame holdouts", fontsize=12)
    fig.savefig(out / "texture_angular_summary.png", dpi=170)
    plt.close(fig)


def selfcheck(out):
    data, packet, truth = _synthetic_inputs()
    train = packet["corner_frame_index"] < 3
    initial = dict(truth, field=np.zeros_like(truth["field"]))
    phi = data["uv"].numpy()
    changed = {k: v.clone() if torch.is_tensor(v) else v for k, v in data.items()}
    for key in ("images", "xy", "z", "ref"):
        changed[key][3] = float("nan")
    p2 = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in packet.items()}
    p2["side_xy"][:, ~train] += 300; p2["depth_mm"][~train] *= 7
    checks, fits = [], {}
    for label, backend, indexed in (("frame_loop", "frame_loop", False), ("batched", "batched", False),
                                    ("batched_indexed", "batched", True)):
        active_data, active_changed = dict(data), dict(changed)
        if indexed:
            active_data["images_file_backed"] = active_changed["images_file_backed"] = True
        a = solve_joint(active_data, [0, 1, 2], packet, train, initial, iterations=6, angular_basis=phi, geometry_backend=backend)
        b = solve_joint(active_changed, [0, 1, 2], p2, train, initial, iterations=6, angular_basis=phi, geometry_backend=backend)
        fits[label] = a
        isolation = max(abs(a["A"]-b["A"]), abs(a["C"]-b["C"]), float(np.max(abs(a["field"]-b["field"]))))
        f = a["field"].reshape(len(phi), -1)
        span = float(np.max(abs(phi @ np.linalg.lstsq(phi, f, rcond=None)[0]-f)))
        checks.append(dict(backend=label, train_test_isolation_max_difference=isolation, final_field_angular_span_error_px=span))
    isolation = max(r["train_test_isolation_max_difference"] for r in checks)
    span = max(r["final_field_angular_span_error_px"] for r in checks)
    if isolation != 0 or span > 1e-6:
        raise AssertionError(dict(train_test_isolation=isolation, angular_span_error=span))
    dump(out / "selfcheck.json", dict(train_test_isolation_max_difference=isolation, final_field_angular_span_error_px=span,
        geometry_backends=checks,
        six_step_backend_differences=dict(A=abs(fits["frame_loop"]["A"]-fits["batched"]["A"]),
            C=abs(fits["frame_loop"]["C"]-fits["batched"]["C"]),
            field_max_abs_px=float(np.max(abs(fits["frame_loop"]["field"]-fits["batched"]["field"])))),
        indexed_image_six_step_differences=dict(A=abs(fits["batched_indexed"]["A"]-fits["batched"]["A"]),
            C=abs(fits["batched_indexed"]["C"]-fits["batched"]["C"]),
            field_max_abs_px=float(np.max(abs(fits["batched_indexed"]["field"]-fits["batched"]["field"])))),
        default_independent_path="Existing solver independent branch retained; E38 prior tests not rerun", iterations=6))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", default=list(engine.DATASETS))
    p.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    p.add_argument("--out", type=Path, default=ROOT/"texture_cpu")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--recompute", action="store_true"); p.add_argument("--selfcheck", action="store_true")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--declare", action="store_true", help="Write the full planned protocol without fitting")
    p.add_argument("--gpu-memory-fraction", type=float, default=.6,
                   help="Allocator budget only; run optical batches serially on the one GPU")
    p.add_argument("--geometry-backend", choices=("frame_loop", "batched"), default="batched",
                   help="Same frame-balanced FP32 objective; batched avoids per-frame field-query dispatch")
    args = p.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4); threadpool_limits(1); bridge._robust_linear = fast_robust_linear
    if args.selfcheck:
        selfcheck(args.out); return
    if args.summarize:
        summarize(args.out, args.datasets); return
    if not args.declare and args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    protocol = dict(date="2026-10-11", source=str(SOURCE), planned_datasets=list(engine.DATASETS),
        device=args.device, geometry_backend=args.geometry_backend,
        image_storage="file-backed original float32 image planes; training indexed by source frame without full-image copies" if args.device == "cpu" else "original in-memory CUDA tensors",
        methods=list(METHODS), iterations=180, points_per_cell=96, seed=38, models=OPTIMIZERS,
        source_domain="E38 MAT nativeXY0 corners; original independent8side LK; actual prefield selected images; not E45 encoded observations",
        split="Original E38 source-key checkerindex5 and within-real-groupindex5; every testsource once; common all8 positive trainingpoints",
        field="Original nativeXY3x4 bilinear field; free8-view or Fv=B(x)*uvXY linear coupling; no center-motion parameter",
        targets="Same per-frame along/transverse Charbonnier plus group-balanced affine photometric loss and canonical increment regularizer",
        reference="Existing archived K/T and SL-derived referenceZ stay fixed; no physical-depth certification",
        scope="All RAW/production/device/remote read-only; no model inference; current White unchanged; no weight selection using tests")
    if args.declare or not (args.out / "protocol.json").exists():
        dump(args.out / "protocol.json", protocol)
    if args.declare:
        return
    for dataset in args.datasets:
        solve_dataset(args, dataset)


if __name__ == "__main__":
    main()
