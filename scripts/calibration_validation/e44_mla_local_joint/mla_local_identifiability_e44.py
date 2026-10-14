"""E44 local finite-difference absorption diagnostics, independent of calibration.

Read completed encoded checker observation packets only. Fit Euclidean training
projectors, not new calibration parameters or reference depths. All field bases
are fixed at alpha0 side positions. Physical identities and E43 splits stay fixed.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT

import argparse
import csv
import gc
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import svd
from threadpoolctl import threadpool_limits

REPO = Path(__file__).resolve().parents[3]
import scripts.calibration_validation.common.mla_refine_eval_e40 as engine
import scripts.calibration_validation.common.texture_sl_corner_bridge as bridge
from scripts.calibration_validation.common.flatfield_scene_e39 import dump, write_csv

ROOT = RUNS_ROOT / 'calibration/20261010_mla_local_joint_e44'
SPLITS = RUNS_ROOT / 'calibration/20261010_mla_holdouts_e43'
PROTOCOLS = ("index5", "depth3", "fov3")
RTOLS = (1e-10, 1e-8, 1e-6)
GRID_HW = (3, 4)


def frozen_protocol():
    return dict(
        schema="E44_local_finite_difference_absorption_v1",
        observation="Same physical checker IDs, actual encoded core9, three frozen RAW candidates alpha0/.5/1",
        signal_half="J_half=(side_half-center_half)-(side0-center0), native XY pixels per half-alpha treatment",
        signal_full="J_full=(side_full-center_full)-(side0-center0), native XY pixels per full-alpha treatment",
        nonlinearity="2*J_half-J_full; includes nonlinear image sampling, encoding, corner localization and noise, not a pure optical derivative",
        curve_design="uv_xy*(1000/Z_mm), uv_xy; coefficients correspond to deltaA/1000 and deltaC",
        field_design="Independent8views*2XYcomponents*3*4bilinear nodes, sampled only at baseline sideXY0",
        parameter_order="curve2 followed by view-major, XY-major, row-major3x4field;194 columns before rank/gauge handling",
        projection="Unweighted Euclidean least squares by direct thinSVD of train-L2-column-normalized design; not main softL1 calibration loss",
        scale="Normalize each column by its training L2 norm; zero columns retain zero entries with divisor1. Test uses training scaling only. Alpha column normalized by training signal L2 norm",
        rank="Thresholds rtol=[1e-10,1e-8,1e-6] times baseline normalized design sigma_max, same absolute threshold before/after alpha column; report all singular values, inactive columns, C-field gauge, not raw dimensional condition as physical evidence",
        alpha_augmentation="Add normalized finite-difference signal as one column. Orthogonal-SVD small augmented matrix gives exact singular values without squaring condition. Rank is a numerical descriptor, not statistical distinguishability",
        eligibility="Three candidates all9valid, finite in-image centers/sides, finite positive inheritedZ; no J magnitude, error or target-reference residual gating. Invalid source points remain in coverage denominator",
        groups="Use exact E43groups_prefit.json sourcekey assignments forindex5/depth3/fov3; do not regroup from new-candidate outcomes",
        train_test="Train projector coefficients on training checker frames only. Apply unchanged coefficients to heldout checker J. Diagnostic targets are observed finite differences, not depth accuracy scores",
        regions="Disjoint3x4nativeFOV cells defined by baseline centerXY0 against true image W/H; same coefficients fit globally then regional residuals described, not separately fitted regional projectors",
        statistical_unit="Point/component energy ratios describe sampled vectors; per-frame and fold outputs retained, no independent p-value from corner/UV repetitions",
        reference="InheritedSL-derivedZ/K/T and nominalboard conditional; not independent physical truth or external optical-center evidence",
        boundary="Local fixed-basis freedom only: excludes changes in field sampling derivative/optimization, no unique optical-center or global nonlinear identifiability certification. Hardware/installation cases separate",
        raw_extraction=False, main_calibration_fit=False, production_writes=False,
    )


def design_matrix(side0, z, uv_vu, image_hw):
    """Use pair-major XY rows, exactly matching canonical field parameter order."""
    nv, n, _ = side0.shape
    uvxy = np.asarray(uv_vu, float)[:, ::-1]
    vi = np.repeat(np.arange(nv), n)
    pi = np.tile(np.arange(n), nv)
    node, weight, inside = bridge._bilinear_basis(side0[vi, pi], image_hw, GRID_HW)
    if not inside.all():
        raise ValueError("Baseline side locations outside fixed field image domain")
    rows, cols, vals = [], [], []
    for c in range(2):
        r = 2*np.arange(len(vi))+c
        rows.extend([r, r]); cols.extend([np.zeros(len(r), int), np.ones(len(r), int)])
        vals.extend([uvxy[vi, c]*1000/z[pi], uvxy[vi, c]])
        for k in range(4):
            rows.append(r); cols.append(2+(vi*2+c)*12+node[:, k]); vals.append(weight[:, k])
    return sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(nv*n*2, 2+nv*2*12)).tocsr()


def normalize_and_svd(x):
    x = np.asarray(x, float)
    norms = np.linalg.norm(x, axis=0)
    scale = np.where(norms > 0, norms, 1.)
    u, s, vt = svd(x/scale, full_matrices=False, lapack_driver="gesdd", check_finite=False)
    return dict(u=u, s=s, vt=vt, column_l2=norms, divisor=scale)


def project(factor, signal, rtol):
    singular = factor["s"]
    cutoff = rtol*singular[0] if len(singular) else 0.
    active = singular > cutoff
    # No heldout rows or targets enter this coefficient calculation.
    coeff = (factor["vt"][active].T @ ((factor["u"][:, active].T@signal)/singular[active]))/factor["divisor"]
    return coeff, active, cutoff


def augmented_spectrum(factor, signal):
    """Exact [normalizedX, normalizedJ] singular values via orthogonal reduction."""
    norm = float(np.linalg.norm(signal))
    if norm == 0:
        return np.r_[factor["s"], 0.], norm
    unit = signal/norm
    along = factor["u"].T@unit
    orthogonal = unit-factor["u"]@along
    n = len(factor["s"])
    small = np.zeros((n+1, n+1))
    small[:n, :n] = np.diag(factor["s"])
    small[:n, -1] = along
    small[-1, -1] = np.linalg.norm(orthogonal)
    return svd(small, compute_uv=False, check_finite=False), norm


def ratio_stats(signal, residual):
    n = int(signal.size)
    if not n:
        return dict(components=0, signal_rms_native_px=None, residual_rms_native_px=None,
                    residual_over_signal_L2=None, one_minus_residual_energy_fraction=None)
    energy = float(np.sum(signal*signal)); error = float(np.sum(residual*residual))
    return dict(components=n, signal_rms_native_px=float(np.sqrt(energy/n)),
                residual_rms_native_px=float(np.sqrt(error/n)),
                residual_over_signal_L2=float(np.sqrt(error/energy)) if energy > 0 else None,
                one_minus_residual_energy_fraction=1-error/energy if energy > 0 else None)


def cell_labels(center, image_hw):
    h, w = image_hw
    ix = np.clip((center[:, 0]/w*4).astype(int), 0, 3)
    iy = np.clip((center[:, 1]/h*3).astype(int), 0, 2)
    return iy*4+ix


def load_checker_data(args, dataset, spec):
    _, source, keys, uv = engine.source_roster(dataset)
    expected_names = [c["name"] for c in spec["candidates"]]
    chosen = [args.baseline, args.half, args.full]
    if len(set(chosen)) != 3 or any(name not in expected_names for name in chosen):
        raise ValueError("Explicit alpha0/.5/1 candidates must be three distinct registered names")
    center = int(np.flatnonzero(np.all(uv == 0, axis=1))[0]); sides = np.flatnonzero(np.any(uv != 0, axis=1))
    arrays = {key: [] for key in ("side0", "center0", "z", "half", "full", "frame_index", "physical_index")}
    coverage = []
    indices = [expected_names.index(name) for name in chosen]
    image_hw = None
    for fi, key in enumerate(keys):
        path = engine.packet_path(args.root, dataset, key)
        if not path.exists():
            raise ValueError(f"Completed bound checker packet missing: {path}")
        with np.load(path, allow_pickle=False) as p:
            if (str(p["dataset"]) != dataset or str(p["key"]) != key or
                p["variants"].astype(str).tolist() != expected_names or
                int(p["variant_order_version"]) < 2 or not np.array_equal(p["uv_vu"], uv)):
                raise ValueError("Observation source/candidate/coreUV identity mismatch")
            if str(p["observer_domain"]) != "encoded_uint8_cornerSubPix_and_LK":
                raise ValueError("Expected same encoded physical-corner observer")
            rows = source["corner_frame_index"] == fi
            if (not np.array_equal(p["corner_index"], source["corner_index"][rows]) or
                not np.array_equal(p["corner_depth_mm"], source["depth_mm"][rows])):
                raise ValueError("Inherited physical corner or referenceZ identity changed")
            xy = np.asarray(p["corner_xy"][indices], float)
            valid = np.asarray(p["corner_valid"][indices], bool)
            z = np.asarray(p["corner_depth_mm"], float)
            hw = p["image_shape_hw"].astype(int)
            if image_hw is not None and not np.array_equal(image_hw, hw):
                raise ValueError("Mixed image domains within one source family")
            image_hw = hw
            h, w = hw
            common = valid.all((0, 1)) & np.isfinite(z) & (z > 0)
            inside = (np.isfinite(xy).all(-1) & (xy[..., 0] >= 0) & (xy[..., 0] <= w-1) &
                      (xy[..., 1] >= 0) & (xy[..., 1] <= h-1)).all((0, 1))
            valid_only = common.copy(); common &= inside
            c = xy[:, center]; s = xy[:, sides]
            signal = s-c[:, None]
            arrays["center0"].append(c[0, common]); arrays["side0"].append(s[0][:, common])
            arrays["z"].append(z[common]); arrays["half"].append((signal[1]-signal[0])[:, common])
            arrays["full"].append((signal[2]-signal[0])[:, common]); arrays["frame_index"].append(np.full(int(common.sum()), fi, int))
            arrays["physical_index"].append(p["corner_index"][common])
            coverage.append(dict(dataset=dataset, key=key, requested_corners=len(z),
                common_valid_positiveZ_corners=int(valid_only.sum()), common_finite_inimage_corners=int(common.sum()),
                extra_geometry_gate_lost=int((valid_only & ~inside).sum()),
                baseline_all9_valid=int(valid[0].all(0).sum()), half_all9_valid=int(valid[1].all(0).sum()),
                full_all9_valid=int(valid[2].all(0).sum()), no_response_error_filter=True))
    data = {k: np.concatenate(v, axis=1 if k in ("side0", "half", "full") else 0) for k, v in arrays.items()}
    data.update(keys=keys, uv_vu=uv[sides], image_shape_hw=image_hw, coverage=coverage)
    data["regions"] = cell_labels(data["center0"], image_hw)
    if not len(data["z"]):
        raise ValueError("No common checker support; retain coverage, no fallback")
    return data


def analyze_dataset(args, dataset, spec):
    out = args.out/dataset; out.mkdir(parents=True, exist_ok=True)
    data = load_checker_data(args, dataset, spec)
    groups = engine.load(args.splits/dataset/"groups_prefit.json")
    if any(set(groups["groups"][scheme]) != set(data["keys"]) for scheme in PROTOCOLS):
        raise ValueError("E43 prefit source-group roster differs")
    dump(out/"source_groups_fixed_before_diagnostic_fit.json", groups)
    write_csv(out/"coverage.csv", data["coverage"])
    x = design_matrix(data["side0"], data["z"], data["uv_vu"], data["image_shape_hw"])
    n = len(data["z"]); nv = len(data["uv_vu"])
    gauge = np.zeros(x.shape[1]); gauge[1] = 1.
    gauge[2:] = np.repeat(-data["uv_vu"][:, ::-1, None], 12, axis=2).reshape(-1)
    gauge_error = float(np.max(abs(x@gauge)))
    row_point = np.tile(np.repeat(np.arange(n), 2), nv)
    frame_rows, region_rows, rank_rows, nonlinear_rows, folds = [], [], [], [], []
    signals = {name: data[name].reshape(-1) for name in ("half", "full")}
    # Independent descriptors keep every response, including large disagreements.
    nonlinearity = 2*data["half"]-data["full"]
    for fi, key in enumerate(data["keys"]):
        point = data["frame_index"] == fi
        nonlinear_rows.append(dict(dataset=dataset, key=key, corners=int(point.sum()),
            **ratio_stats(data["full"][:, point], nonlinearity[:, point])))
    for scheme in PROTOCOLS:
        assignment = groups["groups"][scheme]
        for fold in sorted(set(assignment.values())):
            train_keys = [key for key in data["keys"] if assignment[key] != fold]
            test_keys = [key for key in data["keys"] if assignment[key] == fold]
            train = np.array([assignment[data["keys"][int(fi)]] != fold for fi in data["frame_index"]])
            tr = train[row_point]; te = ~tr
            if train.sum() < 100 or len(train_keys) < 3:
                raise ValueError(f"Insufficient common training source support: {dataset}/{scheme}/{fold}")
            folder = out/scheme/f"fold{fold}"; folder.mkdir(parents=True, exist_ok=True)
            saved = dict(train_point_mask=train, physical_index=data["physical_index"], frame_index=data["frame_index"],
                         J_half=data["half"], J_full=data["full"], center_xy0=data["center0"], reference_Z_mm=data["z"])
            info = dict(dataset=dataset, protocol=scheme, fold=fold, train_keys=train_keys, test_keys=test_keys,
                train_test_source_overlap=sorted(set(train_keys)&set(test_keys)), train_corners=int(train.sum()),
                test_corners=int((~train).sum()), referenceZ_train_range_mm=[float(data["z"][train].min()), float(data["z"][train].max())],
                baseline_fixed_basis=True, fit_target="observed MLA finite differences only", main_calibration_fit=False)
            for model, columns in (("curve", 2), ("curve_field", x.shape[1])):
                matrix = x[:, :columns]
                factor = normalize_and_svd(matrix[tr].toarray())
                saved[model+"__train_column_l2"] = factor["column_l2"]
                saved[model+"__normalized_singular_values"] = factor["s"]
                for target_name, target in signals.items():
                    augmented, magnitude = augmented_spectrum(factor, target[tr])
                    saved[model+"__"+target_name+"__augmented_singular_values"] = augmented
                    for rtol in RTOLS:
                        coeff, active, cutoff = project(factor, target[tr], rtol)
                        prediction = matrix@coeff; residual = target-prediction
                        rank_rows.append(dict(dataset=dataset, protocol=scheme, fold=fold, model=model, response=target_name,
                            relative_threshold=rtol, absolute_threshold=cutoff, columns=columns,
                            nonzero_columns=int(np.sum(factor["column_l2"] > 0)), normalized_rank=int(active.sum()),
                            augmented_rank=int(np.sum(augmented > cutoff)), added_alpha_effective_rank=int(np.sum(augmented > cutoff))-int(active.sum()),
                            normalized_sigma_max=float(factor["s"][0]), smallest_retained_sigma=float(factor["s"][active][-1]) if active.any() else None,
                            normalized_augmented_sigma_min=float(augmented[-1]), response_train_L2_px=magnitude,
                            expected_C_field_gauge_dimension=1 if model=="curve_field" else 0,
                            unretained_dimensions=columns-int(active.sum()), no_physical_condition_inference=True))
                        if rtol == RTOLS[0]:
                            prefix=model+"__"+target_name
                            saved[prefix+"__coefficient_original_units"] = coeff
                            saved[prefix+"__predicted_response"] = prediction.reshape(nv, n, 2)
                            saved[prefix+"__residual_response"] = residual.reshape(nv, n, 2)
                        for role, mask in (("train", tr), ("heldout", te)):
                            for region in (-1, *range(12)):
                                subset = mask if region == -1 else mask&(data["regions"][row_point] == region)
                                region_rows.append(dict(dataset=dataset, protocol=scheme, fold=fold, role=role, model=model,
                                    response=target_name, relative_threshold=rtol, native_FOV_cell="all" if region==-1 else str(region),
                                    ratio_kind="train_global_orthogonal_residual" if role=="train" and region==-1 else "unchanged_train_coefficients_residual",
                                    **ratio_stats(target[subset], residual[subset])))
                            if rtol == RTOLS[0]:
                                for fi, key in enumerate(data["keys"]):
                                    subset = mask&(data["frame_index"][row_point] == fi)
                                    if subset.any():
                                        frame_rows.append(dict(dataset=dataset, protocol=scheme, fold=fold, role=role,
                                            model=model, response=target_name, key=key, **ratio_stats(target[subset], residual[subset])))
                del factor; gc.collect()
            np.savez_compressed(folder/"projection.npz", **saved)
            dump(folder/"fit_info.json", info); folds.append(info)
            print("E44 identifiability", dataset, scheme, "fold", fold, "train", int(train.sum()), "test", int((~train).sum()), flush=True)
    write_csv(out/"per_frame.csv", frame_rows); write_csv(out/"regions.csv", region_rows)
    write_csv(out/"rank.csv", rank_rows); write_csv(out/"finite_difference_nonlinearity.csv", nonlinear_rows)
    summary = dict(dataset=dataset, requested_checker_frames=len(data["keys"]), common_corners=n,
        requested_corners=sum(r["requested_corners"] for r in data["coverage"]), folds=folds,
        C_field_gauge_prediction_max_native_px=gauge_error, region_results_all=[r for r in region_rows if r["native_FOV_cell"]=="all"],
        finite_difference_nonlinearity=ratio_stats(data["full"], nonlinearity),
        rank_results=rank_rows, independent_test_projection=True, production_writes=False)
    dump(out/"summary.json", summary)
    return summary


def mathematical_anchors():
    rng = np.random.default_rng(4400)
    uv = np.array([[-2,0],[-1,0],[0,-2],[0,-1],[0,1],[0,2],[1,0],[2,0]], float)
    n = 80; xy = rng.uniform([0,0], [1279,719], (8,n,2)); z = rng.uniform(700,2200,n)
    x = design_matrix(xy,z,uv,(720,1280)).toarray()
    theta = rng.normal(size=x.shape[1]); fields = theta[2:].reshape(8,2,3,4)
    direct = ((theta[0]*1000/z+theta[1])[None,:,None]*uv[:,::-1,None].transpose(0,2,1) + bridge.sample_field(fields,xy,(720,1280))).reshape(-1)
    factor = normalize_and_svd(x)
    target = x@theta; coeff, active, _ = project(factor,target,RTOLS[0])
    gauge = np.r_[0.,1.,np.repeat(-uv[:,::-1,None],12,axis=2).reshape(-1)]
    white = rng.normal(size=len(target)); beta, _, _ = project(factor,white,RTOLS[0]); orthogonal=white-x@beta
    aug1, _ = augmented_spectrum(factor,target); aug2, _ = augmented_spectrum(factor,orthogonal)
    cutoff=RTOLS[0]*factor["s"][0]
    train=np.arange(len(target))%5!=0
    curve_factor=normalize_and_svd(x[train,:2])
    before,_,_=project(curve_factor,target[train],RTOLS[0])
    changed=target.copy();changed[~train]+=1e6
    after,_,_=project(curve_factor,changed[train],RTOLS[0])
    anchor=dict(design_vs_direct_field_max_native_px=float(np.max(abs(x@theta-direct))),
        C_field_gauge_max_native_px=float(np.max(abs(x@gauge))),
        in_span_projection_max_native_px=float(np.max(abs(target-x@coeff))),
        normalized_rank=int(active.sum()), expected_rank=193,
        in_span_added_rank=int(np.sum(aug1>cutoff))-int(active.sum()),
        orthogonal_added_rank=int(np.sum(aug2>cutoff))-int(active.sum()),
        heldout_target_mutation_train_coefficient_max_difference=float(np.max(abs(before-after))),
        exact_linear_half_full_nonlinearity=float(np.max(abs(2*(target*.5)-target))))
    anchor["status"]="passed" if (anchor["design_vs_direct_field_max_native_px"]<1e-10 and anchor["C_field_gauge_max_native_px"]<1e-12 and
        anchor["in_span_projection_max_native_px"]<1e-10 and anchor["normalized_rank"]==193 and anchor["in_span_added_rank"]==0 and anchor["orthogonal_added_rank"]==1 and
        anchor["heldout_target_mutation_train_coefficient_max_difference"]==0 and anchor["exact_linear_half_full_nonlinearity"]==0) else "failed"
    return anchor


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def aggregate_saved_metrics(rows, group_fields):
    result=[]
    groups={tuple(row[k] for k in group_fields) for row in rows}
    for values in sorted(groups):
        chosen=[row for row in rows if tuple(row[k] for k in group_fields)==values]
        count=sum(int(row["components"]) for row in chosen)
        signal=sum(int(row["components"])*float(row["signal_rms_native_px"])**2 for row in chosen if int(row["components"]))
        residual=sum(int(row["components"])*float(row["residual_rms_native_px"])**2 for row in chosen if int(row["components"]))
        result.append(dict(zip(group_fields,values),frame_or_fold_region_rows=len(chosen),components=count,
            signal_rms_native_px=float(np.sqrt(signal/count)) if count else None,
            residual_rms_native_px=float(np.sqrt(residual/count)) if count else None,
            residual_over_signal_L2=float(np.sqrt(residual/signal)) if signal else None,
            one_minus_residual_energy_fraction=1-residual/signal if signal else None))
    return result


def finalize_saved(args):
    """Re-read source/saved responses and verify arithmetic without refitting."""
    specs=engine.candidate_specs(args.candidate_manifest,args.datasets)
    study=engine.load(args.out/"summary.json")
    all_frames=[];all_regions=[];native=[];checks=[]
    for dataset in args.datasets:
        folder=args.out/dataset
        data=load_checker_data(args,dataset,specs[dataset])
        x=design_matrix(data["side0"],data["z"],data["uv_vu"],data["image_shape_hw"])
        n=len(data["z"]);nv=len(data["uv_vu"])
        row_point=np.tile(np.repeat(np.arange(n),2),nv)
        groups=engine.load(folder/"source_groups_fixed_before_diagnostic_fit.json")["groups"]
        frames=read_csv(folder/"per_frame.csv");regions=read_csv(folder/"regions.csv");ranks=read_csv(folder/"rank.csv")
        frame_map={(r["protocol"],int(r["fold"]),r["role"],r["model"],r["response"],r["key"]):r for r in frames}
        region_map={(r["protocol"],int(r["fold"]),r["role"],r["model"],r["response"],float(r["relative_threshold"]),r["native_FOV_cell"]):r for r in regions}
        rank_map={(r["protocol"],int(r["fold"]),r["model"],r["response"],float(r["relative_threshold"])):r for r in ranks}
        packet_count=0;pred_checks=0;frame_checks=0;region_checks=0;rank_checks=0
        source_error=0.;pred_error=0.;residual_error=0.;metric_error=0.;scale_error=0.;gradient_relative=0.;counts_error=0;overlap=0;rank_error=0

        def compare_metric(record,values):
            nonlocal metric_error,counts_error
            counts_error+=int(int(record["components"])!=values["components"])
            for metric in ("signal_rms_native_px","residual_rms_native_px","residual_over_signal_L2","one_minus_residual_energy_fraction"):
                value=values[metric];stored=record[metric]
                if value is None:counts_error+=int(stored!="")
                else:metric_error=max(metric_error,abs(float(stored)-value))

        for scheme in PROTOCOLS:
            for fold in sorted(set(groups[scheme].values())):
                directory=folder/scheme/f"fold{fold}"
                info=engine.load(directory/"fit_info.json")
                expected_train=np.array([groups[scheme][data["keys"][int(fi)]]!=fold for fi in data["frame_index"]])
                overlap+=len(set(info["train_keys"])&set(info["test_keys"]))
                with np.load(directory/"projection.npz",allow_pickle=False) as p:
                    packet_count+=1
                    counts_error+=int(not np.array_equal(p["train_point_mask"],expected_train))
                    counts_error+=int(not np.array_equal(p["physical_index"],data["physical_index"]))
                    counts_error+=int(not np.array_equal(p["frame_index"],data["frame_index"]))
                    for key,value in (("J_half",data["half"]),("J_full",data["full"]),("center_xy0",data["center0"]),("reference_Z_mm",data["z"])):
                        source_error=max(source_error,float(np.max(abs(p[key]-value))))
                    train=expected_train[row_point]
                    for model,cols in (("curve",2),("curve_field",194)):
                        matrix=x[:,:cols]
                        norms=np.sqrt(np.asarray(matrix[train].power(2).sum(0)).ravel())
                        stored_norms=p[model+"__train_column_l2"]
                        scale_error=max(scale_error,float(np.max(abs(norms-stored_norms))))
                        normalized_train=matrix[train].multiply(1/np.where(stored_norms>0,stored_norms,1.))
                        sigma=p[model+"__normalized_singular_values"]
                        for response in ("half","full"):
                            prefix=model+"__"+response
                            coef=p[prefix+"__coefficient_original_units"]
                            # Independently sample the field, instead of invoking the sparse-design predictor.
                            direct=(coef[0]*1000/data["z"]+coef[1])[None,:,None]*data["uv_vu"][:,::-1,None].transpose(0,2,1)
                            if model=="curve_field":
                                direct+=bridge.sample_field(coef[2:].reshape(8,2,3,4),data["side0"],data["image_shape_hw"])
                            residual=data[response]-direct
                            pred_error=max(pred_error,float(np.max(abs(direct-p[prefix+"__predicted_response"]))))
                            residual_error=max(residual_error,float(np.max(abs(residual-p[prefix+"__residual_response"]))))
                            pred_checks+=1
                            target=data[response].reshape(-1);error=residual.reshape(-1)
                            scale=max(float(np.linalg.norm(target[train])),1e-30)
                            gradient_relative=max(gradient_relative,float(np.max(abs(normalized_train.T@error[train])))/scale)
                            for role,mask in (("train",train),("heldout",~train)):
                                for fi,key in enumerate(data["keys"]):
                                    selected=mask&(data["frame_index"][row_point]==fi)
                                    if selected.any():
                                        compare_metric(frame_map[scheme,fold,role,model,response,key],ratio_stats(target[selected],error[selected]));frame_checks+=1
                                for region in (-1,*range(12)):
                                    selected=mask if region==-1 else mask&(data["regions"][row_point]==region)
                                    label="all" if region==-1 else str(region)
                                    compare_metric(region_map[scheme,fold,role,model,response,RTOLS[0],label],ratio_stats(target[selected],error[selected]));region_checks+=1
                            augmented=p[prefix+"__augmented_singular_values"]
                            magnitude=float(np.linalg.norm(target[train]))
                            for rtol in RTOLS:
                                record=rank_map[scheme,fold,model,response,rtol];cutoff=rtol*sigma[0]
                                base_rank=int(np.sum(sigma>cutoff));aug_rank=int(np.sum(augmented>cutoff))
                                rank_error+=int(int(record["normalized_rank"])!=base_rank or int(record["augmented_rank"])!=aug_rank or
                                    int(record["added_alpha_effective_rank"])!=aug_rank-base_rank)
                                metric_error=max(metric_error,abs(float(record["absolute_threshold"])-cutoff),abs(float(record["response_train_L2_px"])-magnitude));rank_checks+=1
        test_unique_errors=0
        for scheme in PROTOCOLS:
            for model in ("curve","curve_field"):
                for response in ("half","full"):
                    rr=[r["key"] for r in frames if r["protocol"]==scheme and r["role"]=="heldout" and r["model"]==model and r["response"]==response]
                    wanted=[key for fi,key in enumerate(data["keys"]) if np.any(data["frame_index"]==fi)]
                    test_unique_errors+=int(len(rr)!=len(set(rr)) or set(rr)!=set(wanted))
        nonlinear=2*data["half"]-data["full"]
        native.append(dict(dataset=dataset,requested_checker_frames=len(data["keys"]),requested_corners=sum(r["requested_corners"] for r in data["coverage"]),
            common_corners=n,J_half_RMS_native_px=float(np.sqrt(np.mean(data["half"]**2))),
            J_full_RMS_native_px=float(np.sqrt(np.mean(data["full"]**2))),
            two_half_minus_full_RMS_native_px=float(np.sqrt(np.mean(nonlinear**2))),
            nonlinearity_over_full_L2=float(np.linalg.norm(nonlinear)/np.linalg.norm(data["full"])) if np.any(data["full"]) else None))
        checks.append(dict(dataset=dataset,saved_split_packets_checked=packet_count,model_response_predictions_checked=pred_checks,
            per_frame_metric_rows_checked=frame_checks,default_threshold_region_rows_checked=region_checks,rank_threshold_rows_checked=rank_checks,
            source_response_or_reference_max_abs_error=source_error,prediction_direct_field_recalculation_max_native_px=pred_error,
            residual_direct_recalculation_max_native_px=residual_error,metric_recalculation_max_abs=metric_error,
            training_column_L2_sparse_vs_dense_max_abs_difference=scale_error,normalized_train_normal_gradient_relative_max=gradient_relative,
            source_mask_or_count_errors=counts_error,rank_count_errors=rank_error,train_test_source_overlaps=overlap,
            heldout_once_per_protocol_roster_errors=test_unique_errors,
            status="passed" if source_error==0 and pred_error<1e-10 and residual_error<1e-10 and metric_error<1e-10 and scale_error<1e-8 and gradient_relative<1e-8 and counts_error==0 and rank_error==0 and overlap==0 and test_unique_errors==0 and packet_count==11 else "failed"))
        all_frames.extend(frames);all_regions.extend([r for r in regions if float(r["relative_threshold"])==RTOLS[0]])
        del data,x;gc.collect()
    pooled=aggregate_saved_metrics(all_frames,("dataset","protocol","role","model","response"))
    pooled_regions=aggregate_saved_metrics(all_regions,("dataset","protocol","role","model","response","native_FOV_cell"))
    write_csv(args.out/"native_response.csv",native);write_csv(args.out/"pooled_projection.csv",pooled)
    write_csv(args.out/"pooled_regions.csv",pooled_regions)
    validation=dict(status="passed" if all(r["status"]=="passed" for r in checks) else "failed",datasets=checks,
        saved_split_packets_checked=sum(r["saved_split_packets_checked"] for r in checks),
        model_response_predictions_checked=sum(r["model_response_predictions_checked"] for r in checks),
        per_frame_metric_rows_checked=sum(r["per_frame_metric_rows_checked"] for r in checks),
        default_threshold_region_rows_checked=sum(r["default_threshold_region_rows_checked"] for r in checks),
        rank_threshold_rows_checked=sum(r["rank_threshold_rows_checked"] for r in checks),
        scope="Source observation reread and independent direct-field/curve prediction, masks, saved responses, coefficient train-only normal equations, CSV arithmetic. No projector or calibration refit. Threshold1e-10 detailed residuals audited; all3threshold ranks audited. No p-values.")
    dump(args.out/"validation.json",validation)
    study.update(native_response=native,pooled_projection=pooled,pooled_regions=pooled_regions,independent_validation=validation,
        pooling="Energy sums on sampled response vectors; heldoutchecker once perprotocol. Trainingfold repetitions are descriptive only. No independentcorner/UV/fold replication claim.")
    dump(args.out/"summary.json",study)
    plot_saved_summary(args.out,native,pooled)
    if validation["status"]!="passed":raise RuntimeError("Saved-response independent validation failed; inspect validation.json")
    return study


def plot_saved_summary(out,native,pooled):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    datasets=[r["dataset"] for r in native];xx=np.arange(len(datasets))
    for key,label in (("J_half_RMS_native_px","J half"),("J_full_RMS_native_px","J full"),("two_half_minus_full_RMS_native_px","2half-full")):
        axes[0].plot(xx,[r[key] for r in native],"o-",label=label)
    axes[0].set_title("Actual encoded response RMS (native px)");axes[0].legend(fontsize=8)
    lookup={(r["dataset"],r["protocol"],r["role"],r["model"],r["response"]):r for r in pooled}
    for ax,response in zip(axes[1:],("half","full")):
        for scheme in PROTOCOLS:
            ax.plot(xx,[lookup[d,scheme,"heldout","curve_field",response]["residual_over_signal_L2"] for d in datasets],"o-",label=scheme)
        ax.axhline(1,color="gray",ls="--",lw=1);ax.set_title("Heldout residual/signal L2: "+response);ax.legend(fontsize=8)
    for ax in axes:
        ax.set_xticks(xx,[d[4:] for d in datasets],rotation=30);ax.grid(alpha=.2)
    fig.suptitle("Fixed baseline basis; train-only curve+field projectors; finite response, not optical truth")
    fig.tight_layout();fig.savefig(out/"identifiability_summary.png",dpi=145);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("prepare","analyze","summarize"),required=True)
    p.add_argument("--root",type=Path,default=ROOT); p.add_argument("--out",type=Path)
    p.add_argument("--candidate-manifest",type=Path); p.add_argument("--splits",type=Path,default=SPLITS)
    p.add_argument("--datasets",nargs="+",default=list(engine.DATASETS))
    p.add_argument("--baseline",default="ideal_current"); p.add_argument("--half",default="local_half_current"); p.add_argument("--full",default="local_full_current")
    args=p.parse_args(); args.out=args.out or args.root/"identifiability"
    args.candidate_manifest=args.candidate_manifest or args.root/"candidate_manifest.json"
    args.out.mkdir(parents=True,exist_ok=True); threadpool_limits(1)
    # Protocol is defined before reading treatment outcomes or fitting projectors.
    protocol_path=args.out/"protocol.json"
    if protocol_path.exists():
        if engine.load(protocol_path)!=frozen_protocol():raise ValueError("Previously frozen diagnostic protocol differs")
    else:dump(protocol_path,frozen_protocol())
    declared=dict(alpha0=args.baseline,alpha05=args.half,alpha1=args.full,
        candidate_manifest=str(args.candidate_manifest),dataset_list=args.datasets)
    declaration_path=args.out/"declared_variants.json"
    if declaration_path.exists():
        if engine.load(declaration_path)!=declared:raise ValueError("Previously declared diagnostic variants differ")
    else:dump(declaration_path,declared)
    if args.phase=="summarize":
        result=finalize_saved(args)
        print(json.dumps(dict(status=result["independent_validation"]["status"],split_packets=result["independent_validation"]["saved_split_packets_checked"]),ensure_ascii=False));return
    anchor=mathematical_anchors(); dump(args.out/"mathematical_anchors.json",anchor)
    if anchor["status"]!="passed":raise RuntimeError("Local projector mathematical anchors failed")
    if args.phase=="prepare":
        print(json.dumps(dict(status="prepared",protocol=str(args.out/"protocol.json"),anchors=anchor),ensure_ascii=False));return
    if not args.half or not args.full:raise ValueError("Provide explicit registered --half and --full candidate names")
    specs=engine.candidate_specs(args.candidate_manifest,args.datasets)
    results=[]
    for dataset in args.datasets:results.append(analyze_dataset(args,dataset,specs[dataset]));gc.collect()
    dump(args.out/"summary.json",dict(protocol=frozen_protocol(),datasets=results,mathematical_anchors=anchor,
        actual_split_projectors=sum(len(r["folds"])*2 for r in results),no_main_calibration_or_scoring_rerun=True))
    print(json.dumps(dict(status="complete",datasets=args.datasets,split_projectors=sum(len(r["folds"])*2 for r in results)),ensure_ascii=False))


if __name__=="__main__":main()
