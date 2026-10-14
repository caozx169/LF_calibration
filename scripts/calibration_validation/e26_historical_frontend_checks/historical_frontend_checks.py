"""Recompute historical White/MLA diagnostics without modifying source assets.

Scope is the existing D/E/H inventories plus config-resolved assets. No recursive
disk discovery, sensor access, production fitting, or model inference occurs.
Each source file gets a live manifest entry; each historical root gets coverage.
White metrics describe saved exposure fits and internal flat-field consistency,
not physical optical-center accuracy or metric depth accuracy.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT, SCRATCH_ROOT, resolve_runtime_path

import argparse
import csv
import importlib
import inspect
import json
import sys
import subprocess
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import scipy.io as sio
import tifffile

REPO = Path(__file__).resolve().parents[3]
from algorithms.preprocess.view_sampling import (build_lattice_sampling_maps,
    estimate_lattice_unit_vectors, load_centers)
from configs.contracts import (load_config, resolve_viewidxs, viewidxs_to_uvs,
    build_center_grid_viewidxs, build_center_circle_viewidxs)

INVENTORIES = [
    REPO / "docs/calibration/audits/20260925/inventory/assets.json",
    REPO / "docs/calibration/audits/20260925/hdrive_inventory/assets.json",
]
ROOT_INVENTORIES = [
    REPO / "docs/calibration/audits/20260925/inventory/root_inventory.csv",
    REPO / "docs/calibration/audits/20260925/hdrive_inventory/root_inventory.csv",
]
RAW_NAMES = ["slope_map.tif", "bias_map.tif", "fits_map.tif",
             "mla_centers_ideal.npy", "mla_centers_local.npy",
             "sensor_bad_mask.tif", "cmos_bad_pixel_map.tif", "full_img_mask.tif"]
OUTPUT = RUNS_ROOT / 'calibration/20261009_historical_frontend_checks'


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def finite_q(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not values.size:
        return {"n": 0, "p05": None, "median": None, "p95": None}
    return dict(n=int(values.size), **dict(zip(
        ["p05", "median", "p95"], map(float, np.percentile(values, [5, 50, 95])))))


def load_array(path):
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path, mmap_mode="r")
    try:
        return tifffile.memmap(path, mode="r")
    except ValueError:
        return tifffile.imread(path)


def to_json(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    raise TypeError(type(value).__name__)


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, default=to_json)
                             if isinstance(v, (dict, list)) else v for k, v in r.items()})


def asset_manifest_entry(path, role, owner):
    path = Path(path)
    out = dict(path=str(path), role=role, owner=owner, exists=path.exists())
    if not path.exists():
        return out
    out.update(bytes=path.stat().st_size, mtime=path.stat().st_mtime)
    if path.suffix == ".npy":
        arr = np.load(path, mmap_mode="r")
        out.update(shape=list(arr.shape), dtype=str(arr.dtype))
    elif path.suffix.lower() in [".tif", ".tiff"]:
        try:
            with tifffile.TiffFile(path) as tif:
                out.update(shape=list(tif.series[0].shape), dtype=str(tif.series[0].dtype),
                           pages=len(tif.pages))
        except Exception as exc:
            out["header_error"]=f"{type(exc).__name__}: {exc}"
    return out


def grid_regions(array):
    h, w = array.shape[:2]
    regions = {"C": (slice(int(.375*h), int(.625*h)),
                     slice(int(.375*w), int(.625*w))),
               "TL": (slice(0, max(1, int(.1*h))), slice(0, max(1, int(.1*w)))),
               "TR": (slice(0, max(1, int(.1*h))), slice(int(.9*w), w)),
               "BL": (slice(int(.9*h), h), slice(0, max(1, int(.1*w)))),
               "BR": (slice(int(.9*h), h), slice(int(.9*w), w))}
    return {name: finite_q(array[sl]) for name, sl in regions.items()}


def white_proxy(slope, ideal, *, crop_h=None, crop_w=None, flip_h=False, flip_w=False):
    """Compare saved slope before/after current White normalization.

    Sampling 81 views reproduces the production percentile normalization; proxy
    CV is evaluated on circle3.5 only. Bias, bad-pixel filling, exposure
    quantization and actual scene content are deliberately absent.
    """
    viewidxs = resolve_viewidxs("all", 9)
    # viewidxs_to_uvs returns MATLAB one-based [v,u], not signed offsets.
    uvs = viewidxs_to_uvs(viewidxs, 9) - 5
    maps_x, maps_y = build_lattice_sampling_maps(
        ideal, uvs[:, 0], uvs[:, 1], flip_h=flip_h, flip_w=flip_w)
    hh = min(crop_h or ideal.shape[0], ideal.shape[0])
    ww = min(crop_w or ideal.shape[1], ideal.shape[1])
    # Read all 81 views to use exactly the pooled percentile of production.
    views = np.empty((81, hh, ww), np.float32)
    out_of_sensor = 0
    for i in range(81):
        mx, my = maps_x[i, :hh, :ww], maps_y[i, :hh, :ww]
        out_of_sensor += int(np.count_nonzero(
            (mx < 0) | (mx > slope.shape[1]-1) | (my < 0) | (my > slope.shape[0]-1)))
        views[i] = cv2.remap(slope, mx, my, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    del maps_x, maps_y
    good = views[np.isfinite(views) & (views > 0)]
    scale = float(np.percentile(good, 99.95))
    del good
    norms = np.clip(views / (scale + 1e-6), 0, 1)
    selected = np.array(resolve_viewidxs("circle3.5", 9), int)
    raw = views[selected]
    denominator = np.maximum(norms[selected], .8 * norms[40:41])
    corrected = raw / np.maximum(denominator, 1e-6)
    center = views[40]
    valid = np.isfinite(raw).all(axis=0) & (raw > 0).all(axis=0) & (center > 0)
    cv_raw = np.std(raw, axis=0) / np.maximum(np.mean(raw, axis=0), 1e-6)
    cv_corrected = (np.std(corrected, axis=0) /
                    np.maximum(np.mean(corrected, axis=0), 1e-6))
    raw_mean = raw.mean(axis=(1, 2))
    corrected_mean = corrected.mean(axis=(1, 2))
    floored = norms[selected] < .8 * norms[40:41]
    out = dict(
        selected_views=selected.tolist(), n_views=int(len(selected)),
        cropped_shape_hw=[hh, ww], white_percentile=99.95, white_relative_floor=.8,
        white_scale=scale, valid_spatial_count=int(valid.sum()),
        positive_finite_spatial_fraction=float(valid.mean()),
        raw_nonpositive_view_pixel_fraction=float(np.mean(raw<=0)),
        raw_angular_cv=finite_q(cv_raw[valid]),
        corrected_angular_cv=finite_q(cv_corrected[valid]),
        raw_angular_cv_mean=float(np.mean(cv_raw[valid])),
        corrected_angular_cv_mean=float(np.mean(cv_corrected[valid])),
        viewmean_cv_raw=float(np.std(raw_mean)/np.mean(raw_mean)),
        viewmean_cv_corrected=float(np.std(corrected_mean)/np.mean(corrected_mean)),
        floored_view_pixel_fraction=float(np.mean(floored[:, valid])),
        sampling_outside_sensor_fraction=out_of_sensor / views.size,
        limitation="Self-consistency on fitted White slopes; no bias subtraction, "
                   "bad-mask repair, image quantization or independent illumination target. "
                   "An ideal inverse-gain would be tautological; floor leaves residual pupil "
                   "variation. This is not held-out photometry or scene depth accuracy.")
    return out, {"white_center": cv2.resize(center, (320, 240), interpolation=cv2.INTER_AREA),
                 "cv_raw": cv2.resize(cv_raw, (320, 240), interpolation=cv2.INTER_AREA),
                 "cv_corrected": cv2.resize(cv_corrected, (320, 240), interpolation=cv2.INTER_AREA)}


def raw_directory_metrics(root, cfg=None, white=True):
    root = Path(root)
    result = dict(path=str(root), exists=root.is_dir(), errors=[], missing=[])
    arrays = {}
    for name in RAW_NAMES:
        p = root / name
        if p.exists():
            arrays[name] = load_array(p)
        else:
            result["missing"].append(name)
    slope = arrays.get("slope_map.tif")
    ideal, local = arrays.get("mla_centers_ideal.npy"), arrays.get("mla_centers_local.npy")
    if slope is not None:
        result["raw_shape_hw"] = list(slope.shape)
        result["slope_regions"] = grid_regions(slope)
        center = result["slope_regions"]["C"]["median"]
        edges = [result["slope_regions"][k]["median"] for k in ["TL", "TR", "BL", "BR"]]
        result["slope_edge_over_center"] = float(np.mean(edges) / center) if center else None
        result["slope_region_asymmetry_max_min"] = float(max(edges)/min(edges)) if min(edges) > 0 else None
    for name, label in [("bias_map.tif", "bias"), ("fits_map.tif", "fit_r2")]:
        arr = arrays.get(name)
        if arr is None:
            continue
        # Deterministic grid sample bounds memory while spanning entire sensor.
        sampled = arr[::4, ::4]
        result[label] = dict(quantiles=finite_q(sampled), sampling="every fourth row/column",
                             total_pixels=int(arr.size), regions=grid_regions(arr))
        if label == "fit_r2":
            finite = sampled[np.isfinite(sampled)]
            result[label]["fraction_below_0_95"] = float(np.mean(finite < .95))
    for name, label in [("sensor_bad_mask.tif", "sensor_bad"),
                        ("cmos_bad_pixel_map.tif", "cmos_bad"),
                        ("full_img_mask.tif", "full_mask")]:
        arr = arrays.get(name)
        if arr is None:
            continue
        count = int(np.count_nonzero(arr))
        result[label] = dict(count=count, shape=list(arr.shape), pixels=int(arr.size),
                             fraction=count / arr.size, ppm=1e6 * count / arr.size,
                             denominator="mask's own coordinate grid; counts are not unioned")
        if label=="cmos_bad":
            codes,counts=np.unique(arr,return_counts=True)
            result[label]["class_histogram"]={int(k):int(v) for k,v in zip(codes,counts)}
            result[label]["sum_of_codes_not_pixel_count"]=int(np.sum(arr))
    if ideal is not None:
        result["grid_shape_hw"] = list(ideal.shape[:2])
        result["ideal_finite_fraction"] = float(np.isfinite(ideal).all(axis=-1).mean())
        column_step = np.nanmean((ideal[:, -1]-ideal[:, 0])/(ideal.shape[1]-1), axis=0)
        row_step = np.nanmean((ideal[-1]-ideal[0])/(ideal.shape[0]-1), axis=0)
        result["lattice"] = dict(
            coordinates="centers=(y,x); basis below=(y,x)",
            column_step_yx=column_step.tolist(), row_step_yx=row_step.tolist(),
            column_pitch_px=float(np.linalg.norm(column_step)),
            row_pitch_px=float(np.linalg.norm(row_step)),
            inplane_column_angle_deg=float(np.degrees(np.arctan2(column_step[0], column_step[1]))),
            orthogonality_cosine=float(np.dot(column_step, row_step) /
                                       (np.linalg.norm(column_step)*np.linalg.norm(row_step))))
        if local is not None and local.shape == ideal.shape:
            delta = np.linalg.norm(local - ideal, axis=-1)
            result["local_minus_ideal_norm_px"] = finite_q(delta)
            result["local_minus_ideal_regions"] = grid_regions(delta)
            result["local_finite_fraction"] = float(np.isfinite(local).all(axis=-1).mean())
            result["local_minus_ideal_signed_yx"] = np.nanmedian(
                (local-ideal).reshape(-1, 2), axis=0).tolist()
    images = {}
    if white and slope is not None and ideal is not None:
        pp = (cfg or {}).get("preprocess", {})
        result["white_proxy"], images = white_proxy(
            slope, ideal, crop_h=pp.get("crop_h"), crop_w=pp.get("crop_w"),
            flip_h=pp.get("flip_h", False), flip_w=pp.get("flip_w", False))
    return result, images


def center_metrics(path):
    result = dict(path=str(path), exists=Path(path).exists())
    if not result["exists"]:
        return result
    try:
        m = sio.loadmat(path, variable_names=["K", "reproj_error", "camCoord"], squeeze_me=True)
        if "K" in m:
            K = np.asarray(m["K"], float)
            result["K"] = K.tolist()
            result["K_shape"] = list(K.shape)
            result["standard_K_last_row"] = bool(K.shape == (3, 3) and np.allclose(K[2], [0, 0, 1]))
            if K.shape == (3, 3):
                result["focal_px"] = [float(K[0, 0]), float(K[1, 1])]
                result["principal_point_xy"] = [float(K[0, 2]), float(K[1, 2])]
        if "reproj_error" in m:
            result["saved_fit_reprojection_px"] = finite_q(m["reproj_error"])
        if "camCoord" in m:
            xy = np.asarray(m["camCoord"], float)
            if xy.ndim == 2 and xy.shape[1] == 2:
                result["stored_fit_pixel_bbox_xy"] = [np.nanmin(xy, axis=0).tolist(),
                                                       np.nanmax(xy, axis=0).tolist()]
                result["stored_fit_points"] = int(len(xy))
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def config_metrics(cfg, raw_record):
    pp = cfg["preprocess"]
    rawdir = cfg["paths"]["raw_calib"]["asset_dir"]
    grid = raw_record.get("grid_shape_hw")
    crop = [pp["crop_h"], pp["crop_w"]]
    center_idx = (pp["Nnum"]//2)*pp["Nnum"] + pp["Nnum"]//2
    result = dict(dataset=cfg["dataset_name"], raw_asset_dir=str(rawdir),
                  grid_shape_hw=grid, configured_crop_hw=crop,
                  crop_within_grid=all(a <= b for a, b in zip(crop, grid)) if grid else None,
                  angular_Nnum=pp["Nnum"], center_zero_based_all_views=center_idx,
                  center_one_based_all_views=center_idx+1,
                  flip_h=pp["flip_h"], flip_w=pp["flip_w"],
                  center_semantics="du=dv=0 from saved ideal lattice; angular and spatial flips coupled",
                  intrinsic_source=cfg.get("center_calib", {}).get("intrinsic_source"),
                  observed_stacks=[])
    center_path = cfg["paths"]["center_calib"]["asset_dir"] / "iniCamPose.mat"
    result["center_mat"] = center_metrics(center_path)
    stage_path = cfg["paths"]["center_calib"]["asset_dir"] / "center_stage_config.mat"
    if stage_path.exists():
        stage = sio.loadmat(stage_path, squeeze_me=True)
        result["center_stage"] = {k: stage[k].item() if isinstance(stage[k], np.ndarray) and stage[k].ndim == 0
                                  else stage[k] for k in ["centerViewStackIndex", "Nnum", "viewSpec"] if k in stage}
        result["center_stage_index_matches"] = bool(int(stage.get("centerViewStackIndex", -1)) == center_idx+1)
    for entry in cfg["paths"].get("checkerboard_sets", []):
        root = entry["preprocess_dir"]
        if root.exists():
            paths = sorted(p for p in root.glob("*.tif") if not any(
                tag in p.stem for tag in ["_interp", "_z_proj", "_mask"]))
            if paths:
                with tifffile.TiffFile(paths[0]) as tif:
                    shape = list(tif.series[0].shape)
                    result["observed_stacks"].append(dict(path=str(paths[0]), set=entry["name"],
                        shape=shape, pages=len(tif.pages), dtype=str(tif.series[0].dtype),
                        matches_configured_crop=(shape[-2:] == crop)))
    return result


def photometric_metrics(configs):
    paths = set()
    for cfg in configs:
        paths.add(cfg["paths"]["field_calib"]["asset_dir"] / "photometric_field_refine_summary.json")
    paths.update((SCRATCH_ROOT / 'photometric_candidates_fixed_field_heldout').glob("*_summary.json"))
    paths.update((SCRATCH_ROOT / 'photometric_ablation_20260529').glob("*.json"))
    results = []
    for p in sorted(paths):
        if not p.exists():
            continue
        d = read_json(p)
        samples = d.get("samples", [])
        splits = Counter(s.get("image_split", "unspecified") for s in samples)
        image_heldout = d.get("image_heldout", {})
        fit_ids = {(s.get("set"), s.get("name")) for s in samples if s.get("image_split") == "fit"}
        test_ids = {(s.get("set"), s.get("name")) for s in samples if s.get("image_split") == "heldout"}
        holdouts = {k: v for k, v in image_heldout.items() if "heldout_images" in k}
        result = dict(path=str(p), config=d.get("config"), samples=len(samples), split_counts=dict(splits),
                      selected_view_count=len(d.get("selected_views", [])),
                      image_holdout_present=bool(holdouts), image_id_overlap=len(fit_ids & test_ids),
                      heldout_stride=d.get("heldout_stride"), input_stack_semantics=d.get("input_stack_semantics"),
                      stack_postfix=d.get("stack_postfix"), fit=d.get("fit"), holdouts=holdouts,
                      evidence_level="retained result re-aggregated, no refinement rerun",
                      scope="image split is verifiable in metadata; shared calibration assets/reference "
                            "may use all images, so this is not an end-to-end outer-fold depth experiment")
        recomputed = {}
        for key, v in holdouts.items():
            if "initial_all_points" in v and "final_all_points" in v:
                gain = (v["initial_all_points"]-v["final_all_points"]) / v["initial_all_points"]
                recomputed[key] = dict(improvement_fraction=float(gain),
                    saved_minus_recomputed=float(v["improvement_fraction"]-gain),
                    sample_count=v.get("sample_count"))
        result["recomputed_holdout_gains"] = recomputed
        results.append(result)
    return results


def root_coverage(raw_roots, centers, configs):
    rows = []
    for inv in ROOT_INVENTORIES:
        with inv.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                root = Path(row["root"])
                raw = [str(p) for p in raw_roots if p.is_relative_to(root)]
                center = [r["path"] for r in centers if Path(r["path"]).is_relative_to(root)]
                declared = [cfg["dataset_name"] for cfg in configs
                            if cfg["paths"]["output_root"].is_relative_to(root)]
                rows.append(dict(root=str(root), inventory=str(inv), exists_now=root.exists(),
                    inventory_kind=row.get("kind"), inventory_files=row.get("files"),
                    white_mla_asset_dirs=raw, center_mat_assets=center, configured_families=declared,
                    frontend_status="saved_white_mla_recomputed" if raw else
                                    "center_mat_only_recomputed" if center else
                                    "no_saved_white_mla_or_center_mat_located_in_inventory",
                    boundary="Inventory-bounded absence; raw images can still support future center/White "
                             "calibration if exposure and optical-state metadata are recovered; no SL required."))
    return rows


def family_coverage(root_rows, configs):
    matrix=read_json(REPO/"docs/calibration/coverage_matrix.json")
    lookup={r["root"].casefold():r for r in root_rows}
    out=[]
    for fam in matrix["families"]:
        related=[r for r in matrix["root_reconciliation"] if fam["id"] in r.get("family_ids",[])]
        rows=[lookup[r["root"].casefold()] for r in related if r["root"].casefold() in lookup]
        configured=[c["dataset_name"] for c in configs if c["dataset_name"] in fam.get("date_members",[])]
        raw=sorted({x for r in rows for x in r["white_mla_asset_dirs"]})
        center=sorted({x for r in rows for x in r["center_mat_assets"]})
        # A reused raw asset can live outside the family output root (0604).
        raw=sorted(set(raw)|{str(c["paths"]["raw_calib"]["asset_dir"]) for c in configs
                            if c["dataset_name"] in configured})
        if fam["id"]=="1031-scan":
            # Date equality does not bind the 3x3 scanned branch to noscan3.
            configured=[]
            raw=[p for p in raw if "noscan" not in p.casefold()]
            center=[p for p in center if "noscan" not in p.casefold()]
        out.append(dict(family_id=fam["id"],date_members=fam.get("date_members"),
                        local_roots=[r["root"] for r in rows],configured_datasets=configured,
                        raw_asset_dirs=raw,center_mat_paths=center,
                        status="white_mla_recomputed" if raw else "center_mat_only_recomputed" if center else
                               "no_local_saved_frontend_asset_located",
                        prior_white_mla_status=fam.get("checks",{}).get("white_mla",{}).get("status"),
                        limitation="Only linked inventoried assets; modality/hardware identity is not inferred. "
                                   "Remote Ubuntu/P16 coverage is reported separately; absence of SL is no exclusion."))
    return out


def coordinate_anchors(configs):
    """Check indexing/coupled flips against analytic coordinate construction."""
    rr,cc=np.mgrid[:17,:19]
    ideal=np.stack([10+9*rr,11+9*cc],axis=-1).astype(np.float32)
    records=[]
    for fh in [False,True]:
        for fw in [False,True]:
            mx,my=build_lattice_sampling_maps(ideal,np.array([0,0,1]),np.array([0,1,0]),flip_h=fh,flip_w=fw)
            expected=ideal.copy()
            if fh:
                expected=expected[::-1]
            if fw:
                expected=expected[:,::-1]
            errors=[float(np.max(abs(my[0]-expected[...,0]))),
                    float(np.max(abs(mx[0]-expected[...,1]))),
                    float(np.max(abs(mx[1]-mx[0]-(-1 if fw else 1)))),
                    float(np.max(abs(my[2]-my[0]-(-1 if fh else 1))))]
            records.append(dict(flip_h=fh,flip_w=fw,max_raw_pixel_difference=max(errors)))
    actual=[]
    for cfg in configs:
        ideal_path=cfg["paths"]["raw_calib"]["asset_dir"]/"mla_centers_ideal.npy"
        if not ideal_path.exists():
            continue
        ideal=np.load(ideal_path)
        pp=cfg["preprocess"]
        mx,my=build_lattice_sampling_maps(ideal,np.array([0]),np.array([0]),flip_h=pp["flip_h"],flip_w=pp["flip_w"])
        expected=ideal
        if pp["flip_h"]:
            expected=expected[::-1]
        if pp["flip_w"]:
            expected=expected[:,::-1]
        actual.append(dict(dataset=cfg["dataset_name"],center_map_minus_oriented_saved_ideal_max_px=
                           float(max(np.max(abs(mx[0]-expected[...,1])),np.max(abs(my[0]-expected[...,0]))))))
    return dict(synthetic_flips=records,actual_center_maps=actual,
                center_index=dict(zero_based_81=40,one_based_81=41,
                                  one_based_uv=[5,5],signed_du_dv=[0,0]),
                boundary="Coordinate implementation identity only, not physical optical-axis truth or intrinsic accuracy.")


def exposure_holdout_checks(configs,out):
    """Refit numeric-exposure averaged TIFFs on a deterministic sensor grid.

    Alternate exposure settings, not individual pixels or scene images, are held
    out. OLS is performed per sampled sensor pixel. Train and test each retain
    only 10<DN<250; this explicitly censors low and saturated response. Filename
    exposure units are kept as recorded rather than asserted to be milliseconds.
    """
    groups={}
    for cfg in configs:
        root=cfg["paths"]["raw_calib"]["sum_dir"]
        g=groups.setdefault(str(root),dict(root=root,datasets=[],saved_assets=[]))
        g["datasets"].append(cfg["dataset_name"])
        g["saved_assets"].append(cfg["paths"]["raw_calib"]["asset_dir"])
    for root in [Path("E:/rawdata/20251203/white/sum"),Path("E:/rawdata/20251203")]:
        if root.exists() and any(p.stem.replace(".","",1).isdigit() for p in root.glob("*.tif")):
            groups.setdefault(str(root),dict(root=root,datasets=["20251203_white_reference"],saved_assets=[Path("E:/rawdata/20251203")]))
    results=[]
    for group in groups.values():
        root=group["root"]
        paths=sorted((p for p in root.glob("*.tif") if p.stem.replace(".","",1).isdigit()),key=lambda p:float(p.stem))
        rec=dict(sum_dir=str(root),datasets=group["datasets"],numeric_tiffs=len(paths),
                 sample_stride=16,low_threshold=10.,sat_threshold=250.,exposure_units="numeric filename units")
        if len(paths)<6:
            rec["status"]="insufficient_numeric_exposure_images"
            results.append(rec)
            continue
        t=np.asarray([float(p.stem) for p in paths],float)
        arrays=[]
        issues=[]
        shape=None
        used=[]
        for i,p in enumerate(paths):
            try:
                img=load_array(p)
                if img.ndim!=2:
                    raise ValueError(f"expected 2D image, got {img.shape}")
                if shape is None:shape=img.shape
                if img.shape!=shape:raise ValueError(f"shape mismatch {img.shape} vs {shape}")
                arrays.append(np.asarray(img[::16,::16],np.float32).reshape(-1).copy())
                used.append(i)
            except Exception as exc:
                issues.append(dict(path=str(p),error=f"{type(exc).__name__}: {exc}"))
        y=np.stack(arrays,axis=0).astype(np.float64)
        t=t[used]
        valid=np.isfinite(y)&(y>10)&(y<250)
        folds=[]
        for fold in [0,1]:
            train_exp=np.arange(len(t))%2!=fold
            train=valid&train_exp[:,None]
            test=valid&~train_exp[:,None]
            n=train.sum(axis=0)
            st=(train*t[:,None]).sum(axis=0)
            sy=np.where(train,y,0).sum(axis=0)
            stt=(train*t[:,None]**2).sum(axis=0)
            sty=(np.where(train,y,0)*t[:,None]).sum(axis=0)
            denom=n*stt-st**2
            eligible=(n>=3)&(test.sum(axis=0)>=1)&(denom>0)
            a=np.divide(n*sty-st*sy,denom,out=np.zeros_like(st),where=denom>0)
            b=np.divide(sy-a*st,n,out=np.zeros_like(st),where=n>0)
            a0=np.divide(sty,stt,out=np.zeros_like(st),where=stt>0)
            mask=test&eligible[None]
            error=a[None]*t[:,None]+b[None]-y
            error0=a0[None]*t[:,None]-y
            ea=abs(error[mask]);e0=abs(error0[mask])
            folds.append(dict(fold=fold,training_exposures=t[train_exp].tolist(),
                test_exposures=t[~train_exp].tolist(),eligible_sensor_pixels=int(eligible.sum()),
                sampled_sensor_pixels=y.shape[1],eligible_fraction=float(np.mean(eligible)),
                heldout_observations=int(mask.sum()),
                affine_mae_dn=float(ea.mean()),affine_absolute_error_dn=finite_q(ea),
                through_origin_mae_dn=float(e0.mean()),through_origin_absolute_error_dn=finite_q(e0),
                mean_affine_bias_dn=finite_q(b[eligible]),
                mean_affine_slope=finite_q(a[eligible]),
                affine_mae_by_exposure=[dict(exposure=float(t[i]),n=int(mask[i].sum()),
                    mae_dn=float(abs(error[i,mask[i]]).mean())) for i in np.flatnonzero(~train_exp) if mask[i].any()]))
        rec.update(status="exposure_holdout_recomputed",raw_shape_hw=list(shape),
                   tiff_read_errors=issues,used_tiffs=[str(paths[i]) for i in used],
                   exposure_values=t.tolist(),folds=folds,
                   limitation="Averaged White exposures and deterministic sampled pixels; these are not "
                              "independent scene holdouts. Valid-DN censoring and per-pixel eligibility are "
                              "reported; exposure labels are inherited, not independently measured.")
        results.append(rec)
        print("exposure "+str(root)+": affine MAE DN "+str([round(x['affine_mae_dn'],4) for x in folds]),flush=True)
        (out/"exposure_holdout_summary.json").write_text(json.dumps(results,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    write_csv(out/"exposure_holdout_metrics.csv",results)
    write_csv(out/"exposure_input_manifest.csv",[
        asset_manifest_entry(p,"averaged_numeric_exposure_image",r["sum_dir"])
        for r in results for p in Path(r["sum_dir"]).glob("*.tif")
        if p.stem.replace(".","",1).isdigit()])
    return results


def exposure_source_diagnostics(out):
    """Localize observed exposure anomalies; never alter the primary protocol."""
    primary=read_json(out/"exposure_holdout_summary.json")
    results=[]
    for group in primary:
        if not any(x in group["datasets"] for x in ["20251222","20260526_2"]):
            continue
        paths=[Path(p) for p in group["used_tiffs"]]
        t=np.asarray(group["exposure_values"],float)
        y=np.stack([np.asarray(load_array(p)[::16,::16],np.float32).reshape(-1).copy() for p in paths]).astype(np.float64)
        valid=np.isfinite(y)&(y>10)&(y<250)
        rows=[]
        for idx in range(len(t)):
            train=valid.copy()
            train[idx]=False
            n=train.sum(axis=0)
            st=(train*t[:,None]).sum(axis=0)
            sy=np.where(train,y,0).sum(axis=0)
            stt=(train*t[:,None]**2).sum(axis=0)
            sty=(np.where(train,y,0)*t[:,None]).sum(axis=0)
            denom=n*stt-st**2
            a=np.divide(n*sty-st*sy,denom,out=np.zeros_like(st),where=denom>0)
            b=np.divide(sy-a*st,n,out=np.zeros_like(st),where=n>0)
            eligible=(n>=3)&valid[idx]&(denom>0)&(a>0)
            resid=a*t[idx]+b-y[idx]
            effective=(y[idx,eligible]-b[eligible])/a[eligible]
            rows.append(dict(path=str(paths[idx]),nominal_exposure=float(t[idx]),
                n=int(eligible.sum()),mae_dn=float(abs(resid[eligible]).mean()) if eligible.any() else None,
                signed_prediction_minus_observed_dn=finite_q(resid[eligible]),
                effective_exposure_if_other_labels_linear=finite_q(effective),
                effective_over_nominal=finite_q(effective/t[idx])))
        worst=max((r for r in rows if r["mae_dn"] is not None),key=lambda r:r["mae_dn"])
        wi=int(np.flatnonzero(t==worst["nominal_exposure"])[0])
        pairs=[]
        for j in range(len(t)):
            if j==wi:continue
            both=valid[wi]&valid[j]
            if both.any():
                pairs.append(dict(other_exposure=float(t[j]),array_equal_on_sampled_sensor=bool(np.array_equal(y[wi],y[j])),
                    median_intensity_ratio=float(np.median(y[wi,both]/y[j,both]))))
        # Reproduce the production first-above-low / first-saturation interval.
        start=np.argmax(y>10,axis=0)
        has_start=(y>10).any(axis=0)
        sat=np.argmax(y>=250,axis=0)
        sat[~(y>=250).any(axis=0)]=len(t)
        exposure_idx=np.arange(len(t))[:,None]
        fitmask=(exposure_idx>=start[None])&(exposure_idx<sat[None])&has_start[None]
        def betas(mask):
            n=mask.sum(axis=0)
            st=(mask*t[:,None]).sum(axis=0)
            sy=np.where(mask,y,0).sum(axis=0)
            stt=(mask*t[:,None]**2).sum(axis=0)
            sty=(np.where(mask,y,0)*t[:,None]).sum(axis=0)
            denominator=n*stt-st**2
            ok=(n>=3)&(denominator>0)
            a=np.divide(n*sty-st*sy,denominator,out=np.zeros_like(st),where=ok)
            b=np.divide(sy-a*st,n,out=np.zeros_like(st),where=ok)
            return a,b,ok
        a,b,ok=betas(fitmask)
        isolated=fitmask.copy()
        isolated[wi]=False
        ai,bi,oki=betas(isolated)
        compare=ok&oki&(a>0)&(ai>0)
        asset_root=Path("D:/BBNC/Dataset")/("20251222" if "20251222" in group["datasets"] else "20260526_2")/"raw_calib_assets"
        stored=np.asarray(load_array(asset_root/"slope_map.tif")[::16,::16],float).reshape(-1)
        same=ok&(stored>0)
        chosen=np.flatnonzero(ok)[::max(1,int(ok.sum()/128))][:128]
        lstsq_diff=[]
        for pixel in chosen:
            mask=fitmask[:,pixel]
            design=np.column_stack([t[mask],np.ones(mask.sum())]).astype(np.float32)
            fit=np.linalg.lstsq(design,y[mask,pixel].astype(np.float32),rcond=None)[0]
            lstsq_diff.append(float(abs(fit[0]-a[pixel])))
        production=dict(saved_asset=str(asset_root/"slope_map.tif"),sampled_pixels=int(y.shape[1]),
            valid_fit_pixels=int(ok.sum()),stored_positive_comparison_count=int(same.sum()),
            fit_rule="from first DN>10 to first DN>=250; at least three samples; same as ext_slope.py",
            original_minus_stored_slope=finite_q(a[same]-stored[same]),
            original_over_stored_slope_minus1=finite_q(a[same]/stored[same]-1),
            scalar_lstsq_anchor_max_slope_difference=max(lstsq_diff),
            isolated_exposure=worst["nominal_exposure"],comparison_pixel_count=int(compare.sum()),
            isolated_over_original_slope_minus1=finite_q(ai[compare]/a[compare]-1),
            isolated_minus_original_bias_dn=finite_q(bi[compare]-b[compare]),
            status="diagnostic_sensitivity_no_saved_asset_changed",
            limitation="Same interval, only one observation removed. This is an influence diagnostic selected "
                       "after seeing the anomaly; no improved final-depth claim or new official calibration.")
        sampled_shape=[len(range(0,int(k),16)) for k in group["raw_shape_hw"]]
        ratio=np.full(len(compare),np.nan)
        ratio[compare]=ai[compare]/a[compare]-1
        production["isolated_over_original_slope_minus1_regions"]=grid_regions(ratio.reshape(sampled_shape))
        production["angular_proxy_frozen_lattice"]=exposure_angular_proxy(paths,t,wi,asset_root)
        results.append(dict(sum_dir=group["sum_dir"],datasets=group["datasets"],
                            loeo=rows,worst_exposure=worst,worst_vs_others=pairs,
                            production_slope_recheck=production,
                            status="diagnostic_only_no_exposure_removed",
                            limitation="Data-driven source-QC follow-up after the primary alternating-exposure test. "
                                       "Effective exposure assumes remaining filename labels and affine response; "
                                       "it does not identify shutter settings, sensor nonlinearity, or illumination drift."))
        print("LOEO "+str(group["datasets"])+": worst "+str(worst["nominal_exposure"])+", "+str(worst["mae_dn"]),flush=True)
    (out/"exposure_source_diagnostics.json").write_text(json.dumps(results,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    write_csv(out/"exposure_source_diagnostics.csv",[dict(datasets=g["datasets"],**r) for g in results for r in g["loeo"]])
    draw_exposure_figures(results,out)


def exposure_angular_proxy(paths,t,isolated_idx,asset_root):
    """Refit only raw pixels queried by a sampled MLA grid; freeze geometry.

    This avoids making a full replacement slope map. OpenCV's 1/32 fractional
    coordinate table is reproduced and checked against the existing map.
    """
    ideal=np.load(asset_root/"mla_centers_ideal.npy")
    col,row=estimate_lattice_unit_vectors(ideal)
    # Both anomalous current configs use coupled H/W flips and 768x1024 crop.
    sampled=ideal[::-1,::-1][:768,:1024][::16,::16]
    uv=viewidxs_to_uvs(list(range(81)),9)-5
    mx=np.stack([sampled[...,1]-du*col[0]-dv*row[0] for dv,du in uv]).astype(np.float32)
    my=np.stack([sampled[...,0]-du*col[1]-dv*row[1] for dv,du in uv]).astype(np.float32)
    rawshape=load_array(paths[0]).shape
    h,w=rawshape
    ix=np.rint(mx*32).astype(np.int64)
    iy=np.rint(my*32).astype(np.int64)
    x0=ix//32;y0=iy//32
    fx=(ix%32)/32.;fy=(iy%32)/32.
    xs=[np.clip(x0,0,w-1),np.clip(x0+1,0,w-1)]
    ys=[np.clip(y0,0,h-1),np.clip(y0+1,0,h-1)]
    flat=np.stack([ys[0]*w+xs[0],ys[0]*w+xs[1],ys[1]*w+xs[0],ys[1]*w+xs[1]],axis=-1)
    weights=np.stack([(1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy],axis=-1)
    unique,inv=np.unique(flat,return_inverse=True)
    inv=inv.reshape(flat.shape)
    yr,xr=divmod(unique,w)
    y=np.stack([np.asarray(load_array(p)[yr,xr],float) for p in paths])
    start=np.argmax(y>10,axis=0)
    sat=np.argmax(y>=250,axis=0)
    sat[~(y>=250).any(axis=0)]=len(t)
    mask=(np.arange(len(t))[:,None]>=start[None])&(np.arange(len(t))[:,None]<sat[None])&(y>10).any(axis=0)[None]
    def fit(mask):
        n=mask.sum(axis=0)
        st=(mask*t[:,None]).sum(axis=0)
        sy=np.where(mask,y,0).sum(axis=0)
        stt=(mask*t[:,None]**2).sum(axis=0)
        sty=(np.where(mask,y,0)*t[:,None]).sum(axis=0)
        denominator=n*stt-st**2
        ok=(n>=3)&(denominator>0)
        return np.divide(n*sty-st*sy,denominator,out=np.zeros_like(st),where=ok)
    a=fit(mask)
    isolated=mask.copy();isolated[isolated_idx]=False
    ai=fit(isolated)
    stored_array=load_array(asset_root/"slope_map.tif")
    av=np.asarray(stored_array[yr,xr],float)
    stored_views=(av[inv]*weights).sum(axis=-1)
    original_views=(a[inv]*weights).sum(axis=-1)
    isolated_views=(ai[inv]*weights).sum(axis=-1)
    actual=cv2.remap(stored_array,mx[40],my[40],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    center_anchor=float(np.max(abs(actual-stored_views[40])))
    select=np.asarray(resolve_viewidxs("circle3.5",9))
    def metrics(v):
        scale=float(np.percentile(v[np.isfinite(v)&(v>0)],99.95))
        normalized=np.clip(v/(scale+1e-6),0,1)
        gain=1/np.maximum(np.maximum(normalized[select],.8*normalized[40:41]),1e-6)
        corrected=v[select]*gain
        valid=np.isfinite(v[select]).all(axis=0)&(v[select]>0).all(axis=0)
        rawcv=np.std(v[select],axis=0)/np.maximum(np.mean(v[select],axis=0),1e-6)
        cv=np.std(corrected,axis=0)/np.maximum(np.mean(corrected,axis=0),1e-6)
        return dict(positive_finite_spatial_count=int(valid.sum()),
                    raw_cv_mean=float(np.mean(rawcv[valid])),corrected_cv_mean=float(np.mean(cv[valid])),
                    raw_cv=finite_q(rawcv[valid]),corrected_cv=finite_q(cv[valid])),gain,valid
    baseline,bgain,bvalid=metrics(stored_views)
    counterfactual,igain,ivalid=metrics(isolated_views)
    common=bvalid&ivalid
    gainratio=igain/bgain-1
    return dict(mla_sampling_stride=16,sampled_spatial_shape=list(sampled.shape[:2]),n_raw_query_pixels=len(unique),
                original_fit_vs_saved_slope_views_abs=finite_q(abs(original_views-stored_views)),
                opencv_center_interpolation_anchor_max_dn_per_exposure=center_anchor,
                original=baseline,isolated_exposure=counterfactual,
                relative_white_gain_change_on_common_spatial_points=finite_q(gainratio[:,common]),
                limitation="Internal White-slope proxy on every sixteenth MLA, same frozen ideal lattice, "
                           "flips, crop and relative floor. No MLA re-estimation, no scene/model inference, "
                           "no end-to-end precision claim; percentile uses this sampled grid.")


def draw_exposure_figures(results,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(15,4.5),layout="constrained")
    colors=["#225ea8","#d95f0e"]
    for i,g in enumerate(results):
        label="1222" if "20251222" in g["datasets"] else "0526_2"
        points=[r for r in g["loeo"] if r["mae_dn"] is not None]
        axs[0].plot([r["nominal_exposure"] for r in points],[r["mae_dn"] for r in points],".-",label=label,color=colors[i])
        worst=g["worst_exposure"]
        axs[0].annotate(str(int(worst["nominal_exposure"])),(worst["nominal_exposure"],worst["mae_dn"]),xytext=(5,5),textcoords="offset points")
        regions=g["production_slope_recheck"]["isolated_over_original_slope_minus1_regions"]
        names=["TL","TR","C","BL","BR"]
        axs[1].bar(np.arange(5)+(i-.5)*.35,[regions[k]["median"]*100 for k in names],.35,label=label,color=colors[i])
        angular=g["production_slope_recheck"]["angular_proxy_frozen_lattice"]
        axs[2].bar([i-.18,i+.18],[angular["original"]["corrected_cv_mean"],angular["isolated_exposure"]["corrected_cv_mean"]],.35,
                   color=[colors[i],colors[i]],alpha=.65)
        axs[2].text(i-.18,angular["original"]["corrected_cv_mean"],"original",ha="center",va="bottom",fontsize=8,rotation=30)
        axs[2].text(i+.18,angular["isolated_exposure"]["corrected_cv_mean"],"isolate one",ha="center",va="bottom",fontsize=8,rotation=30)
    axs[0].set_xscale("log")
    axs[0].set_xlabel("filename exposure units")
    axs[0].set_ylabel("leave-one-exposure-out MAE (DN)")
    axs[0].set_title("Two response anomalies; no source labels changed")
    axs[0].legend()
    axs[1].set_xticks(np.arange(5),["TL","TR","C","BL","BR"])
    axs[1].set_ylabel("median slope change (%)")
    axs[1].set_title("Influence varies across raw sensor")
    axs[1].legend()
    axs[2].set_xticks([0,1],["1222","0526_2"])
    axs[2].set_ylabel("White angular CV; internal proxy")
    axs[2].set_title("Lower internal CV does not certify calibration")
    ymax=max(g["production_slope_recheck"]["angular_proxy_frozen_lattice"]["original"]["corrected_cv_mean"] for g in results)
    axs[2].set_ylim(0,ymax*1.3)
    fig.suptitle("E26: source-response diagnostics and isolated sensitivity; frozen MLA geometry")
    fig.savefig(out/"exposure_diagnostics.png",dpi=165)
    plt.close(fig)


def equality_checks(raw_roots):
    """Check plausible copies explicitly; no assumption from matching metrics."""
    known_pairs = [
        (Path("D:/BBNC/Dataset/20251031/noscan3/raw_calib_assets"), Path("D:/BBNC/Dataset/20251222/raw_calib_assets")),
        (Path("D:/BBNC/Dataset/white_compare/20251222_white"), Path("D:/BBNC/Dataset/20251222/raw_calib_assets")),
        (Path("D:/BBNC/Dataset/white_compare/20251203_sum"), Path("E:/rawdata/20251203")),
        (Path("D:/BBNC/LF_calibration"), Path("D:/BBNC/Dataset/20251222/raw_calib_assets")),
    ]
    results = []
    for a, b in known_pairs:
        out = dict(source_a=str(a), source_b=str(b), arrays={})
        for name in ["slope_map.tif", "mla_centers_ideal.npy", "mla_centers_local.npy"]:
            if (a/name).exists() and (b/name).exists():
                aa, bb = load_array(a/name), load_array(b/name)
                same_shape = aa.shape == bb.shape
                equal = bool(same_shape and np.array_equal(aa, bb, equal_nan=True))
                row = dict(shape_equal=same_shape, array_equal=equal)
                if same_shape and not equal:
                    stride = (4, 4) if aa.ndim == 2 else (2, 2, 1)
                    sl = tuple(slice(None, None, s) for s in stride)
                    diff = aa[sl].astype(float)-bb[sl].astype(float)
                    row.update(sample_abs_diff=finite_q(abs(diff)), sampling_stride=list(stride))
                out["arrays"][name] = row
        results.append(out)
    return results


def draw_figures(raw_records, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    selected = [r for r in raw_records if r.get("configured_datasets")]
    labels = ["/".join(r["configured_datasets"]) for r in selected]
    fig, axs = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    x = np.arange(len(selected))
    axs[0, 0].bar(x, [r.get("slope_edge_over_center", np.nan) for r in selected])
    axs[0, 0].set_title("Saved White response: corner / center")
    axs[0, 0].set_ylabel("ratio; no sensor/scene accuracy claim")
    axs[0, 1].bar(x, [r.get("local_minus_ideal_norm_px", {}).get("p95", np.nan) for r in selected])
    axs[0, 1].set_title("Local proxy center vs affine ideal: P95")
    axs[0, 1].set_ylabel("raw px; estimator difference")
    width=.36
    axs[1, 0].bar(x-width/2, [r.get("sensor_bad", {}).get("ppm", np.nan) for r in selected],width,label="sensor_bad domain")
    axs[1, 0].bar(x+width/2, [r.get("cmos_bad", {}).get("ppm", np.nan) for r in selected],width,label="cmos_bad domain")
    axs[1, 0].legend(fontsize=8)
    axs[1, 0].set_yscale("log")
    axs[1, 0].set_ylim(3,3e5)
    axs[1, 0].set_ylabel("nonzero per million mask pixels (log scale)")
    axs[1, 0].set_title("Masks: normalize area, retain coordinate domain")
    axs[1, 1].bar(x-width/2,[r.get("white_proxy",{}).get("raw_angular_cv_mean",np.nan) for r in selected],width,label="raw slope")
    axs[1, 1].bar(x+width/2,[r.get("white_proxy",{}).get("corrected_angular_cv_mean",np.nan) for r in selected],width,label="relative-floor correction")
    axs[1, 1].legend(fontsize=8)
    axs[1, 1].set_title("White angular CV: internal proxy on 37 views")
    for ax in axs.flat:
        ax.set_xticks(x,labels,rotation=30,ha="right",fontsize=8)
    fig.suptitle("E26: recomputed front-end diagnostics; no production changes")
    fig.savefig(out/"frontend_comparison.png",dpi=165)
    plt.close(fig)


def run_remote_ubuntu(out):
    """Execute the same diagnostic functions over stdin; no remote file writes."""
    payload = ["from __future__ import annotations\nfrom pathlib import Path\n"
               "import json, sys, time\nimport numpy as np\nimport tifffile, cv2\n",
               "RAW_NAMES = " + repr(RAW_NAMES) + "\n"]
    functions = [finite_q, load_array, to_json, asset_manifest_entry, grid_regions, load_centers,
                 estimate_lattice_unit_vectors, build_lattice_sampling_maps,
                 build_center_grid_viewidxs, build_center_circle_viewidxs,
                 resolve_viewidxs, viewidxs_to_uvs, white_proxy, raw_directory_metrics]
    payload.extend(inspect.getsource(f) + "\n" for f in functions)
    payload.append('''
base=Path('/home/caozx/LFdisp_deploy')
rig=base/'assets/rigs/20260526_2/lf_optics'
derived=base/'data/sessions/camera_lf_calib_20260704_2030/derived'
roots=[rig]+sorted(p for p in derived.iterdir() if p.is_dir() and (p/'mla_centers_ideal.npy').exists())
records=[]
manifest=[]
for root in roots:
    started=time.monotonic()
    cfg={'preprocess':{'crop_h':768,'crop_w':1024,'flip_h':True,'flip_w':True}}
    r,_=raw_directory_metrics(root,cfg,white=True)
    r['host']='Ubuntu'
    if (root/'summary.json').exists():
        r['retained_summary']=json.loads((root/'summary.json').read_text())
    records.append(r)
    manifest.extend(asset_manifest_entry(root/name,name,str(root)) for name in RAW_NAMES)
    print(str(root)+': '+str(round(time.monotonic()-started,1))+' seconds',file=sys.stderr,flush=True)
copy=[]
for root in roots[1:]:
    aa=np.load(rig/'mla_centers_ideal.npy')
    bb=np.load(root/'mla_centers_ideal.npy')
    c={'rig':str(rig),'candidate':str(root),'shape_equal':aa.shape==bb.shape}
    if aa.shape==bb.shape:
        c['array_equal']=bool(np.array_equal(aa,bb,equal_nan=True))
        c['raw_pixel_distance']=finite_q(np.linalg.norm(aa-bb,axis=-1))
    copy.append(c)
print(json.dumps({'date':'2026-10-09','host':'Ubuntu','read_only':True,'raw_asset_dirs':records,
                  'asset_manifest':manifest,'rig_vs_candidate_centers':copy},default=to_json,allow_nan=False))
''')
    cmd=["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "Ubuntu",
         "/home/caozx/miniconda3/envs/lfdisp/bin/python -"]
    run=subprocess.run(cmd,input="\n".join(payload),encoding="utf-8",capture_output=True,timeout=600)
    (out/"remote_ubuntu_stderr.txt").write_text(run.stderr,encoding="utf-8")
    if run.returncode:
        raise RuntimeError(f"Ubuntu read-only diagnostic failed ({run.returncode}): {run.stderr[-1500:]}")
    result=json.loads(run.stdout)
    (out/"remote_ubuntu_summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    write_csv(out/"remote_ubuntu_raw_metrics.csv",result["raw_asset_dirs"])
    write_csv(out/"remote_ubuntu_asset_manifest.csv",result["asset_manifest"])
    print(json.dumps({"ubuntu_asset_dirs":len(result["raw_asset_dirs"])}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--skip-white", action="store_true")
    parser.add_argument("--remote-only", action="store_true",
                        help="Read-only Ubuntu named optics/White directories; save compact JSON locally")
    parser.add_argument("--refresh-ledgers-only",action="store_true",
                        help="Reuse computed raw metrics; refresh root/family tables and coordinate checks")
    parser.add_argument("--exposure-only",action="store_true",
                        help="Exposure-level holdout on existing numeric White TIFFs, sampled sensor grid")
    parser.add_argument("--exposure-diagnostics-only",action="store_true",
                        help="LOEO source diagnostics on the two anomalous exposure groups; no exclusions")
    parser.add_argument("--refresh-white-only",action="store_true",
                        help="Reuse fit/geometry tables, recompute positive-response White proxy and mask codes")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.remote_only:
        run_remote_ubuntu(args.out)
        return
    if args.exposure_diagnostics_only:
        exposure_source_diagnostics(args.out)
        return
    all_assets=[a for p in INVENTORIES for a in read_json(p)]
    configs=[load_config(f"configs.{p.stem}") for p in sorted((REPO/"configs").glob("dataset_*.py"))]
    if args.refresh_white_only:
        summary=read_json(args.out/"summary.json")
        for r in summary["raw_asset_dirs"]:
            root=resolve_runtime_path(r["path"])
            if (root/"slope_map.tif").exists() and (root/"mla_centers_ideal.npy").exists():
                cfg=next((c for c in configs if c["paths"]["raw_calib"]["asset_dir"]==root),{})
                pp=cfg.get("preprocess",{})
                r["white_proxy"],images=white_proxy(load_array(root/"slope_map.tif"),np.load(root/"mla_centers_ideal.npy"),
                    crop_h=pp.get("crop_h"),crop_w=pp.get("crop_w"),flip_h=pp.get("flip_h",False),flip_w=pp.get("flip_w",False))
                if cfg:
                    np.savez_compressed(args.out/(cfg["dataset_name"]+"_white_maps.npz"),**images)
            if (root/"cmos_bad_pixel_map.tif").exists():
                arr=load_array(root/"cmos_bad_pixel_map.tif")
                codes,counts=np.unique(arr,return_counts=True)
                r["cmos_bad"]["class_histogram"]={int(k):int(v) for k,v in zip(codes,counts)}
                r["cmos_bad"]["sum_of_codes_not_pixel_count"]=int(np.sum(arr))
            print("refresh White "+str(root),flush=True)
        (args.out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=to_json,allow_nan=False),encoding="utf-8")
        write_csv(args.out/"raw_asset_metrics.csv",summary["raw_asset_dirs"])
        draw_figures(summary["raw_asset_dirs"],args.out)
        return
    if args.exposure_only:
        exposure_holdout_checks(configs,args.out)
        return
    if args.refresh_ledgers_only:
        summary=read_json(args.out/"summary.json")
        raw_roots=[Path(r["path"]) for r in summary["raw_asset_dirs"]]
        roots=root_coverage(raw_roots,summary["center_mats"],configs)
        families=family_coverage(roots,configs)
        summary["family_coverage"]=families
        summary["coordinate_anchors"]=coordinate_anchors(configs)
        summary["counts"]["family_rows"]=len(families)
        (args.out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=to_json,allow_nan=False),encoding="utf-8")
        write_csv(args.out/"root_coverage.csv",roots)
        write_csv(args.out/"family_coverage.csv",families)
        print(json.dumps(summary["counts"]),flush=True)
        return
    raw_roots=set(Path(a["path"]).parent for a in all_assets
                  if a["name"] in ["slope_map.tif","mla_centers_ideal.npy"])
    raw_roots.update(cfg["paths"]["raw_calib"]["asset_dir"] for cfg in configs)
    raw_roots=sorted(raw_roots)
    records=[]
    manifest=[]
    for root in raw_roots:
        t=time.monotonic()
        cfgs=[cfg for cfg in configs if cfg["paths"]["raw_calib"]["asset_dir"]==root]
        record,images=raw_directory_metrics(root,cfgs[0] if cfgs else None,white=not args.skip_white)
        record["configured_datasets"]=[c["dataset_name"] for c in cfgs]
        record["asset_group_role"]="configured" if cfgs else "historical_or_candidate_variant"
        records.append(record)
        for name in RAW_NAMES:
            manifest.append(asset_manifest_entry(root/name,name,str(root)))
        if images and cfgs:
            np.savez_compressed(args.out/(cfgs[0]["dataset_name"]+"_white_maps.npz"),**images)
        print(f"raw {root}: white={bool(images)}; {time.monotonic()-t:.1f}s",flush=True)
    raw_lookup={r["path"]:r for r in records}
    config_records=[config_metrics(cfg,raw_lookup[str(cfg["paths"]["raw_calib"]["asset_dir"])]) for cfg in configs]
    center_paths=set(Path(a["path"]) for a in all_assets if a["name"].startswith("iniCamPose") and a["name"].endswith(".mat"))
    center_paths.update(cfg["paths"]["center_calib"]["asset_dir"]/"iniCamPose.mat" for cfg in configs)
    center_records=[center_metrics(p) for p in sorted(center_paths)]
    for p in sorted(center_paths):
        manifest.append(asset_manifest_entry(p,"center_mat",str(p.parent)))
    photos=photometric_metrics(configs)
    for p in photos:
        manifest.append(asset_manifest_entry(p["path"],"retained_photometric_result",p.get("config")))
    roots=root_coverage(raw_roots,center_records,configs)
    families=family_coverage(roots,configs)
    equalities=equality_checks(raw_roots)
    summary=dict(date="2026-10-09",script=str(Path(__file__)),scope="inventory-bounded D/E/H plus current configs; remote inventory separate",
                 raw_asset_dirs=records,config_checks=config_records,center_mats=center_records,
                 photometric_results=photos,copy_checks=equalities,family_coverage=families,
                 coordinate_anchors=coordinate_anchors(configs),
                 counts=dict(raw_asset_dirs=len(records),configured_families=len(configs),
                             center_mat_paths=len(center_records),historical_roots=len(roots),
                             existing_manifest_assets=sum(r["exists"] for r in manifest),
                             retained_photometric_runs=len(photos),
                             image_holdout_runs=sum(r["image_holdout_present"] for r in photos)),
                 limitations=["Saved exposure-fit maps summarize old data; exposure fitting not rerun.",
                              "MLA local-minus-ideal is estimator difference, not physical optical-axis error.",
                              "White CV is self-consistency, not held-out scene radiometry.",
                              "Center K/SL stored-fit errors are not held-out accuracy.",
                              "Asset copies/reused White are not independent acquisitions."])
    (args.out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=to_json,allow_nan=False),encoding="utf-8")
    write_csv(args.out/"asset_manifest.csv",manifest)
    write_csv(args.out/"root_coverage.csv",roots)
    write_csv(args.out/"raw_asset_metrics.csv",records)
    write_csv(args.out/"config_checks.csv",config_records)
    write_csv(args.out/"center_mat_metrics.csv",center_records)
    write_csv(args.out/"photometric_results.csv",photos)
    write_csv(args.out/"family_coverage.csv",families)
    draw_figures(records,args.out)
    print(json.dumps(summary["counts"]),flush=True)


if __name__=="__main__":
    main()
