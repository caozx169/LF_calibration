"""E48: paired frame intervals and fixed-reference distance-group holdouts.

Reads frozen E40-format observations; writes derived results below --root only.
The SL-derived reference chain is held fixed and is not independent truth.
No candidate is selected here, and no RAW, production calibration, or camera is
changed. Run as a module, or directly from any working directory.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from configs.contracts import RUNS_ROOT
from algorithms.robust_linear import fast_robust_linear
import scripts.calibration_validation.common.mla_refine_eval_e40 as engine
import scripts.calibration_validation.common.texture_sl_corner_bridge as bridge

DEFAULT_ROOT = RUNS_ROOT / "calibration/20261015_aperture_centers"
E43 = RUNS_ROOT / "calibration/20261010_mla_holdouts_e43"
STATES = ("curve", "field")
SUPPORTS = ("own_support", "all_candidates_common", "pairwise_baseline_common")
METRICS = (
    "mae_mm", "forward_component_rms_px_per_step",
    "transverse_rms_px_per_step", "median_view_MAD_px_per_step",
)
SEED = 20261015
BOOTSTRAPS = 5000
PRACTICAL_IMPROVEMENT = 0.02
REFERENCE_BOUNDARY = (
    "Fixed historical SL-derived Z/K/T and nominal board; conditional observer "
    "comparison, not independently measured physical optical centers or truth."
)
STATISTICAL_BOUNDARY = (
    "Percentile bootstrap of paired whole-frame rows, without model refitting; "
    "shared/overlapping training models, acquisition correlations and reference "
    "uncertainty are not resampled. Intervals are exploratory, unadjusted for "
    "multiple candidates/metrics. The 99% pointwise intervals are a conservative "
    "sensitivity check, not a simultaneous/family-wise coverage proof for five "
    "candidates. Nonsignificance is not equivalence."
)


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2,
                               allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No completed rows: {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(clean(v), ensure_ascii=False)
                             if isinstance(v, (dict, list, tuple, np.ndarray))
                             else clean(v) for k, v in row.items()})


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def number(value):
    if value is None or value == "":
        return None
    result = float(value)
    return result if np.isfinite(result) else None


def setup(args):
    root = args.root.resolve()
    manifest = args.candidate_manifest or root / "candidate_manifest.json"
    spec = engine.candidate_specs(manifest, [args.dataset])[args.dataset]
    return root, manifest, spec


def evaluation_root(root, dataset, protocol):
    return root / ("eval" if protocol == "index5" else "depth3") / dataset


def load_observation(root, frame, corners, keys, uv, spec):
    """Read only numerical fields used here, excluding large image patch caches."""
    names = [c["name"] for c in spec["candidates"]]
    center = int(np.flatnonzero(np.all(uv == 0, axis=1))[0])
    sides = np.flatnonzero(np.any(uv != 0, axis=1))
    checker = frame["set_type"] == "checker"
    with np.load(engine.packet_path(root, frame["dataset"], frame["key"]),
                 allow_pickle=False) as saved:
        if (str(saved["dataset"]) != frame["dataset"] or
                str(saved["key"]) != frame["key"] or
                saved["variants"].astype(str).tolist() != names or
                not np.array_equal(saved["uv_vu"], uv) or
                int(saved["variant_order_version"]) < 2 or
                str(saved["observer_domain"]) != "encoded_uint8_cornerSubPix_and_LK"):
            raise ValueError("Observation source/candidate/core9/observer identity differs")
        if str(saved["set_type"]) != frame["set_type"]:
            raise ValueError("Observation source type differs")
        declared_grids = [str(engine.resolve_runtime_path(p).resolve()).casefold()
                          for p in saved["candidate_grid_paths"].astype(str)]
        requested_grids = [str(Path(c["grid_yx0_path"]).resolve()).casefold()
                           for c in spec["candidates"]]
        if declared_grids != requested_grids:
            raise ValueError("Observation grid paths/order differ from frozen candidate manifest")
        z = saved["corner_depth_mm" if checker else "depth_mm"].copy()
        physical = saved["corner_index" if checker else "source_feature_index"].copy()
        xy = saved["corner_xy"] if checker else saved["side_xy"]
        xy0 = xy[:, center].copy() if checker else saved["center_xy"].copy()
        xy = xy[:, sides].copy()
        if checker:
            ok0 = saved["corner_valid"][:, center].copy()
            valid = saved["corner_valid"][:, sides] & ok0[:, None]
        else:
            ok0 = saved["center_transport_valid"].copy()
            valid = saved["valid"][:, sides].copy()
        shape = saved["image_shape_hw"].copy()
        image_stats = saved["image_statistics"].copy()
        replay_mae = float(saved["production_replay_mae_dn"])
        replay_max = float(saved["production_replay_max_dn"])
        declared_raw = str(saved["source_raw_path"])
        source_centers = saved["source_center_xy"].copy()
    if declared_raw.casefold() != frame["source_raw_path"].casefold():
        raise ValueError("Observation RAW binding differs from fixed E39 manifest")
    if checker:
        rows = corners["corner_frame_index"] == keys.index(frame["key"])
        expected_z, expected_id = corners["depth_mm"][rows], corners["corner_index"][rows]
    else:
        group, stem = frame["key"].rsplit("/", 1)
        with np.load(engine.E38 / "tracker/packets" / frame["dataset"] /
                     group / (stem + ".npz"), allow_pickle=False) as tracker:
            expected_z = tracker["depth_mm"].copy()
            if not np.array_equal(source_centers, tracker["center_xy"]):
                raise ValueError("Frozen natural-feature source coordinates changed")
        expected_id = np.arange(len(expected_z))
    if not np.array_equal(z, expected_z) or not np.array_equal(physical, expected_id):
        raise ValueError("Frozen physical feature IDs/reference Z changed")
    if xy0.shape != (len(names), len(z), 2) or xy.shape != (len(names), 8, len(z), 2):
        raise ValueError("Observation candidate/point axes differ")
    candidates = [dict(center_xy=xy0[v], side_xy=xy[v], valid=valid[v],
                       depth_mm=z, uv_vu=uv[sides], image_shape_hw=shape)
                  for v in range(len(names))]
    eligible = np.all(valid, axis=1) & np.isfinite(z)[None] & (z[None] > 0)
    return dict(dataset=frame["dataset"], key=frame["key"], group=frame["group"],
                set_type=frame["set_type"], candidates=candidates, eligible=eligible,
                depth_mm=z, physical_index=physical, center_ok=ok0,
                image_statistics=image_stats, production_replay_mae_dn=replay_mae,
                production_replay_max_dn=replay_max)


def checker_inputs(root, dataset, spec):
    frames, corners, keys, uv = engine.source_roster(dataset)
    records = [load_observation(root, f, corners, keys, uv, spec)
               for f in frames if f["set_type"] == "checker"]
    if len(records) != len(keys) or {r["key"] for r in records} != set(keys):
        raise ValueError("Complete fixed checker roster required")
    packets = []
    for v in range(len(spec["candidates"])):
        parts = [r["candidates"][v] for r in records]
        packets.append(dict(center_xy=np.concatenate([p["center_xy"] for p in parts]),
                            side_xy=np.concatenate([p["side_xy"] for p in parts], axis=1),
                            valid=np.concatenate([p["valid"] for p in parts], axis=1),
                            depth_mm=np.concatenate([p["depth_mm"] for p in parts]),
                            uv_vu=parts[0]["uv_vu"], image_shape_hw=parts[0]["image_shape_hw"],
                            corner_frame_index=np.concatenate([
                                np.full(len(r["depth_mm"]), keys.index(r["key"]), int)
                                for r in records]),
                            frame_binding_status=np.array("E48_frozen_E38_physical_ID_Z")))
    common = np.logical_and.reduce([np.all(p["valid"], axis=0) for p in packets])
    common &= np.isfinite(packets[0]["depth_mm"]) & (packets[0]["depth_mm"] > 0)
    groups_path = E43 / dataset / "groups_prefit.json"
    grouped = engine.load(groups_path)
    groups = grouped["groups"]["depth3"]
    if set(groups) != set(keys) or set(groups.values()) != {0, 1, 2}:
        raise ValueError("Frozen E43 depth3 source groups differ")
    return packets, common, records, keys, groups, groups_path


def masks(eligible, inverse, baseline):
    all_obs = np.all(eligible, axis=0)
    own_depth = eligible & np.all(inverse, axis=1)
    pair_obs = eligible & eligible[baseline][None]
    pair_depth = pair_obs & np.all(inverse, axis=1) & np.all(inverse[baseline], axis=0)[None]
    return dict(all_observation_common_mask=all_obs,
                all_depth_common_mask=all_obs & np.all(inverse, axis=(0, 1)),
                own_depth=own_depth, pairwise_observation_mask=pair_obs,
                pairwise_depth_mask=pair_depth)


def support_masks(support, comparison, variant, names, baseline, eligible, domains):
    v = names.index(variant)
    if support == "own_support":
        return eligible[v], domains["own_depth"][v]
    if support == "all_candidates_common":
        return domains["all_observation_common_mask"], domains["all_depth_common_mask"]
    if support != "pairwise_baseline_common" or comparison not in names or comparison == names[baseline]:
        raise ValueError("Unknown comparison support")
    c = names.index(comparison)
    if v not in (baseline, c):
        raise ValueError("Pairwise row is not bound to its candidate/baseline")
    return domains["pairwise_observation_mask"][c], domains["pairwise_depth_mask"][c]


def tails(prediction, z, mask):
    error = np.abs(prediction[mask] - z[mask])
    return dict(absolute_depth_error_p95_mm=float(np.percentile(error, 95)) if len(error) else None,
                absolute_depth_error_p99_mm=float(np.percentile(error, 99)) if len(error) else None,
                absolute_depth_error_max_mm=float(error.max()) if len(error) else None,
                positive_prediction_max_mm=float(prediction[mask].max()) if len(error) else None)


def depth3(args):
    root, manifest, spec = setup(args)
    packets, common, records, keys, groups, groups_path = checker_inputs(root, args.dataset, spec)
    names = [c["name"] for c in spec["candidates"]]
    baseline = names.index(spec["baseline"])
    out = evaluation_root(root, args.dataset, "depth3")
    bridge._robust_linear = fast_robust_linear
    fits, arrays, fit_rows, spans = {}, {}, [], {}
    frame_index = packets[0]["corner_frame_index"]
    frame_group = np.array([groups[k] for k in keys])
    for fold in range(3):
        train = common & (frame_group[frame_index] != fold)
        train_keys = [k for k in keys if groups[k] != fold]
        test_keys = [k for k in keys if groups[k] == fold]
        if train.sum() < 100 or len(train_keys) < 3 or set(train_keys) & set(test_keys):
            raise ValueError("Insufficient or overlapping fixed depth3 split")
        train_z = packets[0]["depth_mm"][train]
        spans[fold] = [float(train_z.min()), float(train_z.max())]
        arrays[f"training_point_mask__fold{fold}"] = train
        for name, packet in zip(names, packets):
            curve = bridge.fit_global_curve(packet, train)
            field = bridge.fit_corner_calibration(packet, train, grid_hw=(3, 4), field_mode="vector")
            for state, fit in (("curve", dict(curve, field=np.zeros_like(field["field"]))),
                               ("field", field)):
                fits[name, fold, state] = fit
                prefix = f"{name}__fold{fold}__{state}"
                arrays[prefix + "__field"] = fit["field"]
                arrays[prefix + "__A"] = np.array(fit["A"])
                arrays[prefix + "__C"] = np.array(fit["C"])
                fit_rows.append(dict(dataset=args.dataset, protocol="depth3", variant=name,
                                     fold=fold, state=state, A=fit["A"], C=fit["C"],
                                     train_keys=train_keys, test_keys=test_keys,
                                     train_point_count=int(train.sum()), natural_frames_used_in_fit=0,
                                     field_grid_hw=[3, 4], reference_Z_train_range_mm=spans[fold],
                                     field_node_support_weight=field.get("field_node_support_weight"),
                                     fit_diagnostics=fit.get("fit_diagnostics")))
        print(f"E48 depth3 fitted {args.dataset} fold {fold}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "fits.npz", **arrays, training_common_point_mask=common,
                        variants=np.array(names), uv_vu=packets[0]["uv_vu"])
    dump(out / "fit_info.json", dict(dataset=args.dataset, protocol="depth3", fit_rows=fit_rows,
                                     checker_keys=keys, common_train_points=int(common.sum()),
                                     groups_prefit_path=str(groups_path), groups=groups,
                                     candidate_manifest=str(manifest), candidate_selection="none",
                                     curve="D=A/Z_mm+C; b=0; training-only per-candidate A/C",
                                     field="same eight-view 2D 3x4 joint A/C+field, endpoint bilinear",
                                     reference_boundary=REFERENCE_BOUNDARY))
    rows, coverage = [], []
    for record in records:
        key, z, eligible = record["key"], record["depth_mm"], record["eligible"]
        fold = groups[key]
        values = {(v, state): engine.geometry(record["candidates"][v], fits[name, fold, state])
                  for v, name in enumerate(names) for state in STATES}
        inverse = np.stack([[values[v, state]["inverse_valid"] for state in STATES]
                            for v in range(len(names))])
        domains = masks(eligible, inverse, baseline)
        below, above = z < spans[fold][0], z > spans[fold][1]
        for v, name in enumerate(names):
            for si, state in enumerate(STATES):
                coverage.append(dict(dataset=args.dataset, protocol="depth3", key=key,
                                     set_type="checker", variant=name, fold=fold, state=state,
                                     requested_points=len(z), input_eligible_points=int(eligible[v].sum()),
                                     valid_inverse_points=int(np.sum(eligible[v] & inverse[v, si])),
                                     inverse_failures=int(np.sum(eligible[v] & ~inverse[v, si])),
                                     center_corner_failures=int(np.sum(~record["center_ok"][v])),
                                     center_transport_failures=0,
                                     test_outside_training_Z_points=int(np.sum(eligible[v] & (below | above))),
                                     low_clip_fraction=float(record["image_statistics"][v, 0]),
                                     high_clip_fraction=float(record["image_statistics"][v, 1])))
            comparisons = [("own_support", ""), ("all_candidates_common", "")]
            if v != baseline:
                comparisons.append(("pairwise_baseline_common", name))
            else:
                comparisons.extend(("pairwise_baseline_common", n) for n in names if n != name)
            for support, comparison in comparisons:
                obs, depth = support_masks(support, comparison, name, names, baseline, eligible, domains)
                for state in STATES:
                    value, fit = values[v, state], fits[name, fold, state]
                    rows.append(dict(dataset=args.dataset, protocol="depth3", key=key,
                                     set_type="checker", group=record["group"], fold=fold,
                                     support=support, comparison_candidate=comparison, variant=name,
                                     state=state, A=fit["A"], C=fit["C"], n_requested=len(z),
                                     n_eligible=int(eligible[v].sum()),
                                     invalid_inverse=int(np.sum(eligible[v] & ~value["inverse_valid"])),
                                     forward_all_eligible_rms_px=float(np.sqrt(np.mean(
                                         value["residual_native_xy"][:, eligible[v]] ** 2))) if eligible[v].any() else None,
                                     **engine.score_geometry(value, z, obs, depth),
                                     **tails(value["predicted_depth_mm"], z, depth)))
        dest = out / "details" / record["group"] / (key.rsplit("/", 1)[1] + ".npz")
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest, variants=np.array(names), states=np.array(STATES), depth_mm=z,
                            physical_index=record["physical_index"],
                            predicted_depth_mm=np.stack([[values[v, s]["predicted_depth_mm"] for s in STATES]
                                                         for v in range(len(names))]),
                            D_per_view=np.stack([[values[v, s]["D_per_view"] for s in STATES]
                                                for v in range(len(names))]),
                            inverse_valid=inverse, eligible=eligible,
                            **{k: a for k, a in domains.items() if k != "own_depth"},
                            reference_Z_below_train=below, reference_Z_above_train=above,
                            uv_vu=packets[0]["uv_vu"])
    write_csv(out / "per_frame.csv", rows)
    write_csv(out / "coverage.csv", coverage)
    dump(out / "summary.json", dict(dataset=args.dataset, protocol="depth3", baseline=spec["baseline"],
                                    candidate_names=names, checker_frames=len(keys), real_frames_scored=0,
                                    candidate_selection="none; all frozen candidates reported",
                                    frame_counting="Each held-out checker frame once per candidate/state/support",
                                    results=engine.summarize_rows(rows), reference_boundary=REFERENCE_BOUNDARY))


def bootstrap(base, candidate, rng):
    base, candidate = np.asarray(base, float), np.asarray(candidate, float)
    if not len(base):
        return dict(frames=0)
    indices = rng.integers(0, len(base), (BOOTSTRAPS, len(base)))
    bs, cs = base[indices].mean(1), candidate[indices].mean(1)
    difference = candidate - base
    relative = np.divide(bs - cs, bs, out=np.full_like(bs, np.nan), where=bs != 0)
    relative_valid = relative[np.isfinite(relative)]
    interval = np.percentile(relative_valid, [2.5, 97.5]) if len(relative_valid) else [None, None]
    interval99 = np.percentile(relative_valid, [.5, 99.5]) if len(relative_valid) else [None, None]
    return dict(frames=len(base), baseline_frame_mean=float(base.mean()),
                candidate_frame_mean=float(candidate.mean()),
                candidate_minus_baseline=float(difference.mean()),
                candidate_minus_baseline_ci95=np.percentile(cs - bs, [2.5, 97.5]).tolist(),
                candidate_minus_baseline_ci99=np.percentile(cs - bs, [.5, 99.5]).tolist(),
                relative_improvement_fraction=float((base.mean() - candidate.mean()) / base.mean())
                if base.mean() != 0 else None,
                relative_improvement_ci95=clean(interval),
                relative_improvement_ci99=clean(interval99),
                relative_bootstraps_valid=len(relative_valid),
                candidate_wins=int(np.sum(difference < 0)), ties=int(np.sum(difference == 0)))


def threshold_interpretation(interval):
    lo, hi = interval
    if lo is None or hi is None:
        return "undefined_relative_improvement"
    if lo >= PRACTICAL_IMPROVEMENT:
        return "interval_supports_at_least_2pct_improvement"
    if hi < PRACTICAL_IMPROVEMENT:
        return "interval_excludes_2pct_improvement_in_this_conditional_domain"
    return "2pct_improvement_unresolved_by_interval"


def unique_rows(rows):
    index = {}
    for r in rows:
        k = (r["key"], r["set_type"], r["support"], r["comparison_candidate"], r["variant"], r["state"])
        if k in index:
            raise ValueError(f"Duplicate primary frame row: {k}")
        index[k] = r
    return index


def expected_row_ids(names, baseline):
    result = {(support, "", name, state) for support in SUPPORTS[:2]
              for name in names for state in STATES}
    result |= {("pairwise_baseline_common", candidate, name, state)
               for candidate in names if candidate != baseline
               for name in (baseline, candidate) for state in STATES}
    return result


def summarize(args):
    root, manifest, spec = setup(args)
    names = [c["name"] for c in spec["candidates"]]
    baseline, rng = spec["baseline"], np.random.default_rng(SEED)
    intervals, tails_rows, coverage_rows, fit_notes = [], [], [], []
    for protocol in args.protocols:
        src = evaluation_root(root, args.dataset, protocol)
        rows = read_csv(src / "per_frame.csv")
        unique_rows(rows)
        cov = read_csv(src / "coverage.csv")
        info = engine.load(src / "fit_info.json")
        fit_notes.append(dict(protocol=protocol, fit_rows=len(info["fit_rows"]),
                              common_train_points=info["common_train_points"],
                              fit_info_path=str(src / "fit_info.json")))
        for support in SUPPORTS:
            for kind in sorted({r["set_type"] for r in rows}):
                for name in names:
                    if name == baseline:
                        continue
                    comparison = name if support == "pairwise_baseline_common" else ""
                    for state in STATES:
                        selected = [r for r in rows if (r["support"], r["set_type"], r["comparison_candidate"], r["state"])
                                    == (support, kind, comparison, state)]
                        b = {r["key"]: r for r in selected if r["variant"] == baseline}
                        c = {r["key"]: r for r in selected if r["variant"] == name}
                        if not b or set(b) != set(c):
                            raise ValueError("Candidate/baseline primary frame rosters differ")
                        for metric in METRICS:
                            paired = [k for k in sorted(b) if number(b[k][metric]) is not None and
                                      number(c[k][metric]) is not None]
                            result = bootstrap([number(b[k][metric]) for k in paired],
                                               [number(c[k][metric]) for k in paired], rng)
                            result.update(dataset=args.dataset, protocol=protocol, support=support,
                                          set_type=kind, variant=name, baseline=baseline, state=state,
                                          metric=metric, units="mm" if metric == "mae_mm" else "px/step",
                                          requested_frames=len(b), paired_frame_keys=paired,
                                          excluded_nonfinite_frame_keys=sorted(set(b) - set(paired)),
                                          point_domain_comparison="different candidate-specific points"
                                          if support == "own_support" else "same physical points",
                                          practical_improvement_fraction=PRACTICAL_IMPROVEMENT if metric == "mae_mm" else None,
                                          practical_interpretation=threshold_interpretation(result["relative_improvement_ci95"])
                                          if metric == "mae_mm" and paired else None,
                                          practical_interpretation_ci99_sensitivity=threshold_interpretation(result["relative_improvement_ci99"])
                                          if metric == "mae_mm" and paired else None)
                            intervals.append(result)
        # E40's original index5 CSV has no point tails; recover them from the
        # saved prediction packets on precisely the corresponding support.
        frame_rows = {}
        for row in rows:
            frame_rows.setdefault(row["key"], []).append(row)
        for key, selected in frame_rows.items():
            group, stem = key.rsplit("/", 1)
            with np.load(src / "details" / group / (stem + ".npz"), allow_pickle=False) as detail:
                prediction = detail["predicted_depth_mm"]
                z, eligible, inverse = detail["depth_mm"], detail["eligible"], detail["inverse_valid"]
                domains = masks(eligible, inverse, names.index(baseline))
                for row in selected:
                    _, depth = support_masks(row["support"], row["comparison_candidate"], row["variant"],
                                             names, names.index(baseline), eligible, domains)
                    point_tails = tails(prediction[names.index(row["variant"]), STATES.index(row["state"])], z, depth)
                    tails_rows.append(dict(row, protocol=protocol, **point_tails,
                                           tail_scope="point-level tails within this frame; no positive-Z upper clipping; empty supports retained"))
        for name in names:
            for kind in sorted({r["set_type"] for r in cov}):
                for state in STATES:
                    chosen = [r for r in cov if (r["variant"], r["set_type"], r["state"]) == (name, kind, state)]
                    coverage_rows.append(dict(protocol=protocol, variant=name, set_type=kind, state=state,
                                              frames=len(chosen),
                                              **{k: sum(int(r[k]) for r in chosen) for k in (
                                                  "requested_points", "input_eligible_points", "valid_inverse_points", "inverse_failures",
                                                  "center_corner_failures", "center_transport_failures")}))
    out = root / "geometry_summary"
    dump(out / "paired_bootstrap.json", dict(dataset=args.dataset, candidate_manifest=str(manifest),
                                             seed=SEED, resamples=BOOTSTRAPS, confidence=0.95,
                                             confidence_levels=[.95, .99], protocols=args.protocols,
                                             estimator="frame mean difference and fractional reduction of paired frame means",
                                             relative_sign="positive means candidate MAE/residual is smaller",
                                             practical_margin_fraction=PRACTICAL_IMPROVEMENT,
                                             candidate_selection="none; every frozen candidate is reported",
                                             fit_notes=fit_notes, results=intervals,
                                             reference_boundary=REFERENCE_BOUNDARY,
                                             statistical_boundary=STATISTICAL_BOUNDARY))
    write_csv(out / "paired_bootstrap.csv", intervals)
    write_csv(out / "coverage_totals.csv", coverage_rows)
    write_csv(out / "per_frame_with_tails.csv", tails_rows)
    print(f"E48 paired intervals: {len(intervals)}, outputs {out}", flush=True)


def independent_geometry(packet, A, C, field):
    """Independent endpoint bilinear interpolation and formula recalculation."""
    xy = np.asarray(packet["side_xy"], float)
    h, w = packet["image_shape_hw"]
    ny, nx = field.shape[-2:]
    sampled = np.empty_like(xy)
    for v in range(len(field)):
        x, y = xy[v].T
        inside = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
        gx = np.clip(np.where(np.isfinite(x), x, 0) * (nx - 1) / (w - 1), 0, nx - 1)
        gy = np.clip(np.where(np.isfinite(y), y, 0) * (ny - 1) / (h - 1), 0, ny - 1)
        ix, iy = np.minimum(gx.astype(int), nx - 2), np.minimum(gy.astype(int), ny - 2)
        tx, ty = gx - ix, gy - iy
        for axis in range(2):
            f = field[v, axis]
            sampled[v, :, axis] = ((1 - tx) * (1 - ty) * f[iy, ix] + tx * (1 - ty) * f[iy, ix + 1] +
                                   (1 - tx) * ty * f[iy + 1, ix] + tx * ty * f[iy + 1, ix + 1])
        sampled[v, ~inside] = np.nan
    # Subtraction retains the recorded observer dtype, as in the E40 engine.
    displacement = np.subtract(packet["side_xy"], packet["center_xy"][None]) - sampled
    uv = np.asarray(packet["uv_vu"], float)[:, ::-1]
    norm = np.sqrt(np.sum(uv * uv, axis=1))
    d = (displacement[..., 0] * uv[:, 0, None] + displacement[..., 1] * uv[:, 1, None]) / (norm * norm)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        prediction = A / (d.mean(0) - C)
        expected_d = A / packet["depth_mm"] + C
        residual = displacement - expected_d[None, :, None] * uv[:, None]
    transverse = (-displacement[..., 0] * uv[:, 1, None] + displacement[..., 1] * uv[:, 0, None]) / (norm * norm)[:, None]
    return dict(predicted_depth_mm=prediction, inverse_valid=np.isfinite(prediction) & (prediction > 0),
                D_per_view=d, residual_native_xy=residual,
                residual_per_step_xy=residual / norm[:, None, None], transverse_per_step=transverse)


def independent_metrics(value, z, obs, depth):
    error = value["predicted_depth_mm"][depth] - z[depth]
    d = value["D_per_view"][:, obs]
    result = dict(n_observation_points=int(np.sum(obs)), n_depth_points=int(np.sum(depth)),
                  n_common=int(np.sum(depth)), mae_mm=float(np.mean(np.abs(error))) if len(error) else None,
                  bias_mm=float(np.mean(error)) if len(error) else None,
                  forward_component_rms_native_px=float(np.sqrt(np.mean(value["residual_native_xy"][:, obs] ** 2))) if obs.any() else None,
                  forward_component_rms_px_per_step=float(np.sqrt(np.mean(value["residual_per_step_xy"][:, obs] ** 2))) if obs.any() else None,
                  transverse_rms_px_per_step=float(np.sqrt(np.mean(value["transverse_per_step"][:, obs] ** 2))) if obs.any() else None,
                  median_view_MAD_px_per_step=float(np.median(np.median(np.abs(d - np.median(d, axis=0)), axis=0))) if obs.any() else None)
    result.update(tails(value["predicted_depth_mm"], z, depth))
    return result


def validate(args):
    root, manifest, spec = setup(args)
    names, baseline_name = [c["name"] for c in spec["candidates"]], spec["baseline"]
    baseline = names.index(baseline_name)
    frames, corners, keys, uv = engine.source_roster(args.dataset)
    packets, common, _, _, groups, _ = checker_inputs(root, args.dataset, spec)
    manifest_data = engine.load(manifest)
    failures, maxima, counts = [], {}, {}

    def require(condition, message):
        if not condition:
            failures.append(message)

    def compare(label, actual, expected, atol=1e-7):
        actual, expected = np.asarray(actual), np.asarray(expected)
        require(actual.shape == expected.shape, f"{label}: shape differs")
        if actual.shape != expected.shape:
            return
        finite = np.isfinite(actual) & np.isfinite(expected)
        error = float(np.max(np.abs(actual[finite] - expected[finite]))) if finite.any() else 0.
        maxima[label] = max(maxima.get(label, 0.), error)
        require(bool(np.allclose(actual, expected, rtol=1e-10, atol=atol, equal_nan=True)),
                f"{label}: numeric mismatch {error}")

    require(manifest_data.get("scene_scores_used") is False,
            "Manifest must explicitly attest scene_scores_used=false")
    require(bool(manifest_data.get("candidate_selection")),
            "Manifest lacks candidate freezing/selection description")
    anchor_path = root / "eval/baseline_anchors.json"
    if anchor_path.exists():
        anchors = engine.load(anchor_path)
        require(anchors.get("status") == "passed", "Baseline anchors did not pass")
        requested_anchor = [r for r in anchors.get("checks", []) if r.get("dataset") == args.dataset]
        require(len(requested_anchor) >= 1 and all(r.get("passed") for r in requested_anchor),
                "Requested dataset has no passing baseline anchor")
        require(all(r.get("generic_vs_real_E39_Decoder_max_abs_float") == 0 and
                    r.get("generic_vs_public_core9_max_abs_dn") == 0 for r in requested_anchor),
                "Baseline anchor numeric replay differences are nonzero")
    else:
        anchors = None
        require(False, "Baseline anchor file absent")
    for protocol in args.protocols:
        src = evaluation_root(root, args.dataset, protocol)
        rows, cov = read_csv(src / "per_frame.csv"), read_csv(src / "coverage.csv")
        unique_rows(rows)
        info = engine.load(src / "fit_info.json")
        with np.load(src / "fits.npz", allow_pickle=False) as saved:
            saved_fits = {k: saved[k].copy() for k in saved.files}
        require(saved_fits["variants"].astype(str).tolist() == names, "Fit candidate axis differs")
        require(np.array_equal(saved_fits["training_common_point_mask"], common), "Shared checker training mask differs")
        folds = range(5 if protocol == "index5" else 3)
        group_map = {k: i % 5 for i, k in enumerate(keys)} if protocol == "index5" else groups
        expected_fit_ids = {(n, f, s) for n in names for f in folds for s in STATES}
        actual_fit_ids = [(r["variant"], int(r["fold"]), r["state"]) for r in info["fit_rows"]]
        require(len(actual_fit_ids) == len(set(actual_fit_ids)) and set(actual_fit_ids) == expected_fit_ids,
                f"{protocol}: incomplete or duplicate fit roster")
        for fit in info["fit_rows"]:
            fold = int(fit["fold"])
            expected_train = {k for k in keys if group_map[k] != fold}
            expected_test = set(keys) - expected_train
            require(set(fit["train_keys"]) == expected_train and set(fit["test_keys"]) == expected_test,
                    f"{protocol}: frozen train/test frame identities differ")
            require(not (set(fit["train_keys"]) & set(fit["test_keys"])), "Train/test frame overlap")
            require(fit.get("natural_frames_used_in_fit") == 0, "Natural frame used in fit")
            require(fit.get("field_grid_hw") == [3, 4], "Field complexity differs")
            prefix = f"{fit['variant']}__fold{fold}__{fit['state']}"
            field = saved_fits[prefix + "__field"]
            require(field.shape == (8, 2, 3, 4), "Saved field complexity differs")
            require(fit["state"] != "curve" or not np.any(field), "Curve state has nonzero field")
            compare("fit_info_A", fit["A"], saved_fits[prefix + "__A"])
            compare("fit_info_C", fit["C"], saved_fits[prefix + "__C"])
            mask = common & np.array([group_map[keys[i]] != fold for i in packets[0]["corner_frame_index"]])
            require(int(fit["train_point_count"]) == int(mask.sum()), "Shared training point count differs")
            if protocol == "depth3":
                require(np.array_equal(mask, saved_fits[f"training_point_mask__fold{fold}"]), "Saved depth3 training mask differs")
        selected_frames = [f for f in frames if protocol == "index5" or f["set_type"] == "checker"]
        rows_by_key, coverage_by_key = {}, {}
        for row in rows:
            rows_by_key.setdefault(row["key"], []).append(row)
        for row in cov:
            coverage_by_key.setdefault(row["key"], []).append(row)
        require(set(rows_by_key) == {f["key"] for f in selected_frames}, f"{protocol}: primary frame roster differs")
        require(set(coverage_by_key) == set(rows_by_key), f"{protocol}: coverage frame roster differs")
        checked_rows, checked_frames, replay_max, replay_mae = 0, 0, 0., 0.
        for frame in selected_frames:
            record = load_observation(root, frame, corners, keys, uv, spec)
            replay_max = max(replay_max, record["production_replay_max_dn"])
            replay_mae = max(replay_mae, record["production_replay_mae_dn"])
            if frame["set_type"] == "checker":
                fold = group_map[frame["key"]]
            else:
                real_keys = sorted(f["key"] for f in frames if f["set_type"] == "real" and f["group"] == frame["group"])
                fold = real_keys.index(frame["key"]) % 5
            values = {}
            for v, name in enumerate(names):
                for state in STATES:
                    p = f"{name}__fold{fold}__{state}"
                    values[v, state] = independent_geometry(record["candidates"][v], float(saved_fits[p + "__A"]),
                                                            float(saved_fits[p + "__C"]), saved_fits[p + "__field"])
            inverse = np.stack([[values[v, s]["inverse_valid"] for s in STATES] for v in range(len(names))])
            eligible = record["eligible"]
            domains = masks(eligible, inverse, baseline)
            detail_path = src / "details" / frame["group"] / (frame["key"].rsplit("/", 1)[1] + ".npz")
            with np.load(detail_path, allow_pickle=False) as detail:
                require(detail["variants"].astype(str).tolist() == names and detail["states"].astype(str).tolist() == list(STATES), "Detail candidate/state axis differs")
                require(np.array_equal(detail["depth_mm"], record["depth_mm"]), "Detail reference Z differs")
                require(np.array_equal(detail["eligible"], eligible), "Detail observation eligibility differs")
                require(np.array_equal(detail["inverse_valid"], inverse), "Detail inverse-valid mask differs")
                for label in ("all_observation_common_mask", "all_depth_common_mask", "pairwise_observation_mask", "pairwise_depth_mask"):
                    require(np.array_equal(detail[label], domains[label]), f"{label}: saved support differs")
                compare("predicted_depth_mm", detail["predicted_depth_mm"],
                        np.stack([[values[v, s]["predicted_depth_mm"] for s in STATES] for v in range(len(names))]))
                compare("D_per_view", detail["D_per_view"],
                        np.stack([[values[v, s]["D_per_view"] for s in STATES] for v in range(len(names))]), atol=1e-9)
            row_ids = {(r["support"], r["comparison_candidate"], r["variant"], r["state"])
                       for r in rows_by_key[frame["key"]]}
            require(row_ids == expected_row_ids(names, baseline_name), "Frame support/state rows incomplete")
            for row in rows_by_key[frame["key"]]:
                v, si = names.index(row["variant"]), STATES.index(row["state"])
                require(int(row["fold"]) == fold and row["set_type"] == frame["set_type"], "Frame fold/type identity differs")
                obs, depth = support_masks(row["support"], row["comparison_candidate"], row["variant"], names, baseline, eligible, domains)
                expected = independent_metrics(values[v, row["state"]], record["depth_mm"], obs, depth)
                for metric, value in expected.items():
                    if metric not in row:
                        continue  # E40 index5 CSV predates explicit point-tail columns.
                    actual = number(row[metric])
                    if value is None:
                        require(actual is None, f"{metric}: nonempty score on empty support")
                    elif actual is None:
                        require(False, f"{metric}: missing finite score")
                    else:
                        compare(metric, actual, value)
                require(int(row["n_requested"]) == len(record["depth_mm"]) and
                        int(row["n_eligible"]) == int(eligible[v].sum()) and
                        int(row["invalid_inverse"]) == int(np.sum(eligible[v] & ~inverse[v, si])), "Per-frame coverage counts differ")
                checked_rows += 1
            coverage_ids = [(r["variant"], r["state"]) for r in coverage_by_key[frame["key"]]]
            require(len(coverage_ids) == len(set(coverage_ids)) and set(coverage_ids) == {(n, s) for n in names for s in STATES}, "Coverage candidate/state rows incomplete")
            for row in coverage_by_key[frame["key"]]:
                v, si = names.index(row["variant"]), STATES.index(row["state"])
                expected = dict(requested_points=len(record["depth_mm"]), input_eligible_points=int(eligible[v].sum()),
                                valid_inverse_points=int(np.sum(eligible[v] & inverse[v, si])),
                                inverse_failures=int(np.sum(eligible[v] & ~inverse[v, si])),
                                center_corner_failures=int(np.sum(~record["center_ok"][v])) if frame["set_type"] == "checker" else 0,
                                center_transport_failures=int(np.sum(~record["center_ok"][v])) if frame["set_type"] == "real" else 0)
                require(all(int(row[k]) == value for k, value in expected.items()), "Coverage CSV differs from independent masks")
                compare("low_clip_fraction", number(row["low_clip_fraction"]), record["image_statistics"][v, 0])
                compare("high_clip_fraction", number(row["high_clip_fraction"]), record["image_statistics"][v, 1])
            checked_frames += 1
        require(replay_max == 0 and replay_mae == 0, "Retranslated current baseline differs from production encoding")
        counts[protocol] = dict(frames=checked_frames, score_rows=checked_rows,
                                fit_models=len(info["fit_rows"]), maximum_production_replay_dn=replay_max,
                                maximum_production_replay_mae_dn=replay_mae,
                                train_test_frame_overlaps=sum(len(set(r["train_keys"]) & set(r["test_keys"]))
                                                              for r in info["fit_rows"]))
    report = dict(status="passed" if not failures else "failed", failure_count=len(failures),
                  failures=failures[:100], dataset=args.dataset, counts=counts,
                  numerical_max_abs_difference=maxima, baseline_anchors=anchors,
                  candidate_selection_attestation=dict(scene_scores_used=manifest_data.get("scene_scores_used"),
                                                       candidate_selection=manifest_data.get("candidate_selection"),
                                                       limitation="Explicit provenance attestation; historical selection intent is not numerically identifiable from output arrays"),
                  reference_boundary=REFERENCE_BOUNDARY, statistical_boundary=STATISTICAL_BOUNDARY,
                  validation_scope="No refit/RAW decode: independent field interpolation, forward/inverse formula, primary metrics, masks/counts, physical source IDs/Z, frozen split identities and encoded production replay")
    dump(root / "geometry_summary/validation.json", report)
    print(json.dumps(clean(dict(status=report["status"], failures=len(failures), counts=counts)), indent=2))
    if failures:
        raise AssertionError("E48 numerical/source/split validation failed; see geometry_summary/validation.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("depth3", "summarize", "validate"), required=True)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dataset", default="20251222")
    parser.add_argument("--candidate-manifest", type=Path)
    parser.add_argument("--protocols", nargs="+", choices=("index5", "depth3"), default=["index5", "depth3"])
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        {"depth3": depth3, "summarize": summarize, "validate": validate}[args.phase](args)


if __name__ == "__main__":
    main()
