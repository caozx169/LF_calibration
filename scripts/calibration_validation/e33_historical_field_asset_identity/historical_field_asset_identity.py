"""E33: file-bound production field observation identity and coordinate audit.

No raw/production mutations. Old pooled matching is replayed only as a diagnostic
and never supplies source identity to the strict result. Variable trailing board
segments remain unresolved unless a per-file boundary has independent evidence.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.optimize import linear_sum_assignment
import tifffile

ROOT = Path(__file__).resolve().parents[3]
import scripts.calibration_validation.common.corner_2x2_half_table as C
import scripts.calibration_validation.common.corner_correction_family as F
import scripts.calibration_validation.common.deploy_history_validation as H

MAIN = ("20251222", "20260524", "20260526_2", "20260526")
FIELDS = ("impts2d_valid", "uv_offsets", "uvs", "viewidxs", "norm_disparitys", "norm_disparitys_valid",
          "fieldoffset", "uv_index_base", "uv_order", "offset_component_order", "block_axis_order",
          "image_size", "a", "b", "c", "files_path", "valid_files_path", "valid_files", "depths_valid")


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def write_json(p, x):
    p.write_text(json.dumps(clean(x), ensure_ascii=False, indent=2), encoding="utf-8")


def texts(a):
    out = []
    for item in np.asarray(a, dtype=object).ravel():
        if isinstance(item, np.ndarray):
            out.append("".join(item.astype(str).ravel()))
        else:
            out.append(str(item))
    return out


def scalar_text(a):
    return "".join(np.asarray(a).astype(str).ravel())


def npath(p):
    return str(p).replace("\\", "/").lower().rstrip("/")


def load_mat(path):
    try:
        return sio.loadmat(path, variable_names=FIELDS)
    except NotImplementedError:
        import h5py
        result = {}
        with h5py.File(path) as f:
            for key in FIELDS:
                if key not in f:
                    continue
                a = f[key]
                kind = a.attrs.get("MATLAB_class", b"")
                if kind == b"char":
                    result[key] = np.array(["".join(chr(int(v)) for v in a[()].ravel())])
                elif kind == b"cell":
                    strings = []
                    for ref in a[()].ravel():
                        strings.append(np.array(["".join(chr(int(v)) for v in f[ref][()].ravel())]))
                    result[key] = np.asarray(strings, dtype=object)
                elif isinstance(a, h5py.Dataset):
                    values = a[()]
                    result[key] = np.transpose(values, tuple(range(values.ndim-1, -1, -1)))
        return result


def disparity(points, uv, order="vu"):
    center = np.flatnonzero(np.all(uv == 0, axis=1))
    if len(center) != 1:
        raise ValueError("nonunique_center")
    center = int(center[0])
    dv, du = (uv[:, 0], uv[:, 1]) if order == "vu" else (uv[:, 1], uv[:, 0])
    den = du*du+dv*dv
    den = den.copy()
    den[center] = 1
    delta = points-points[:, :, center, None]
    d = (delta[:, 0]*du[None, :] + delta[:, 1]*dv[None, :])/den[None, :]
    d[:, center] = np.nan
    return d, center


def candidate_paths():
    paths = {}
    for name in ("inventory", "hdrive_inventory"):
        inventory = ROOT / "docs/calibration/audits/20260925" / name / "assets.json"
        for item in json.loads(inventory.read_text(encoding="utf-8")):
            filename = item.get("name", "").lower()
            if "field_calibration" in filename and filename.endswith(".mat"):
                paths.setdefault(str(Path(item["path"])), []).append(str(inventory))
    # Bounded discovery: seven configured output asset directories, including
    # direct backup children, never an unrestricted drive traversal.
    for cfg in sorted((ROOT / "configs").glob("dataset_*.py")):
        tree = ast.parse(cfg.read_text(encoding="utf-8"))
        for statement in tree.body:
            if isinstance(statement, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CONFIG" for t in statement.targets):
                config = ast.literal_eval(statement.value)
                assetdir = Path(config["paths"]["output_root"]) / "field_calib_assets"
                expected = assetdir / "field_calibration.mat"
                paths.setdefault(str(expected), []).append(str(cfg))
                if assetdir.exists():
                    for path in assetdir.rglob("field_calibration*.mat"):
                        paths.setdefault(str(path), []).append(str(cfg))
                break
    return paths


def inspect_asset(path, sources):
    row = dict(path=str(path), discovered_by=sources, exists=path.exists())
    if "/tmp/pytest" in npath(path):
        row["status"] = "excluded_synthetic_test_fixture"
        return row
    if not path.exists():
        row["status"] = "configured_or_inventoried_missing"
        return row
    try:
        m = load_mat(path)
    except Exception as exc:
        row.update(status="load_failed", error=repr(exc))
        return row
    row["status"] = "inspected"
    row["fields"] = {k: list(v.shape) for k, v in m.items() if not k.startswith("_")}
    for key in ("uv_order", "offset_component_order", "block_axis_order"):
        row[key] = scalar_text(m[key]) if key in m else None
    row["uv_index_base"] = int(np.asarray(m["uv_index_base"]).ravel()[0]) if "uv_index_base" in m else None
    row["image_size_hw"] = np.asarray(m["image_size"]).astype(int).ravel().tolist() if "image_size" in m else None
    row["pixel_coordinate_base"] = "not_declared_by_uv_index_base"
    for key in ("a", "b", "c"):
        if key in m:
            val = np.asarray(m[key], float)
            finite = val[np.isfinite(val)]
            row[key] = dict(shape=list(val.shape), finite=int(len(finite)),
                            min=float(finite.min()) if len(finite) else np.nan,
                            max=float(finite.max()) if len(finite) else np.nan,
                            unique_finite=int(len(np.unique(finite))))
    if "valid_files_path" in m:
        row["n_valid_files"] = len(texts(m["valid_files_path"]))
    sibling_coef = path.parent / "coef.mat"
    if sibling_coef.exists() and all(k in m for k in ("a", "b", "c")):
        co = sio.loadmat(sibling_coef)
        row["sibling_coef_path"] = str(sibling_coef)
        checks = {}
        for key in ("a", "b", "c"):
            if key not in co:
                continue
            cv = float(np.asarray(co[key]).ravel()[0])
            fv = np.asarray(m[key], float)
            delta = cv-fv if key == "b" else cv+fv
            checks[key] = dict(exported_value=cv, min_abs_export_rule_diff=float(np.min(np.abs(delta))),
                               max_abs_export_rule_diff=float(np.max(np.abs(delta))))
        row["coef_export_sign_checks"] = checks
    if "uv_offsets" not in m:
        row["coordinate_status"] = "uv_offsets_not_retained"
        return row
    uv = np.asarray(m["uv_offsets"], float)
    if uv.ndim != 2 or uv.shape[1] != 2:
        row["coordinate_status"] = "unexpected_uv_shape"
        return row
    centers = np.flatnonzero(np.all(uv == 0, axis=1))
    row["n_views"] = len(uv)
    row["center_local_indices_0based"] = centers.tolist()
    row["uv_offsets"] = uv.tolist()
    if len(centers) != 1:
        row["coordinate_status"] = "nonunique_center"
        return row
    center = int(centers[0])
    row["coordinate_status"] = "unique_center"
    if "uvs" in m:
        uvs = np.asarray(m["uvs"], float)
        row["center_uvs"] = uvs[center].tolist()
        row["uv_offsets_vs_uvs_center_maxdiff"] = float(np.max(np.abs((uvs-uvs[center])-uv)))
        if "viewidxs" in m:
            indices = np.asarray(m["viewidxs"]).ravel().astype(int)
            row["center_page_saved_index"] = int(indices[center])
            base = row["uv_index_base"]
            choices = []
            if base in (0, 1):
                for grid in range(1, 26):
                    if np.any(uvs < base) or np.any(uvs >= grid+base):
                        continue
                    for order in ("row_major_vu", "column_major_vu"):
                        pp = ((uvs[:, 0]-base)*grid+uvs[:, 1]-base+base) if order.startswith("row") else (
                            (uvs[:, 1]-base)*grid+uvs[:, 0]-base+base)
                        if np.array_equal(pp.astype(int), indices):
                            choices.append(dict(grid=grid, order=order, index_base=base))
            row["page_layout_exact_candidates"] = choices
    if "fieldoffset" in m:
        field = np.asarray(m["fieldoffset"], float)
        row["fieldoffset_shape"] = list(field.shape)
        view_axes = [i for i, size in enumerate(field.shape) if size == len(uv)]
        if len(view_axes) == 1:
            values = np.take(field, center, axis=view_axes[0])
            row["fieldoffset_center_absmax_px"] = float(np.nanmax(np.abs(values)))
            row["fieldoffset_nonfinite_count"] = int((~np.isfinite(field)).sum())
        else:
            row["fieldoffset_gauge_status"] = "ambiguous_view_axis"
    if "impts2d_valid" in m:
        points = np.asarray(m["impts2d_valid"], float)
        row["n_observer_rows"] = points.shape[0]
        row["source_row_boundaries"] = "not_recoverable_from_total_rows_divided_by_files"
        if points.ndim == 3 and points.shape[1:] == (2, len(uv)) and "norm_disparitys" in m:
            nd = np.asarray(m["norm_disparitys"], float).reshape(len(uv), -1).T
            declared_mask = (np.asarray(m["norm_disparitys_valid"]).reshape(len(uv), -1).T.astype(bool)
                             if "norm_disparitys_valid" in m else np.isfinite(nd))
            # Check both formulae independently. Metadata/source chooses axes;
            # neither formula is selected by metric-depth agreement.
            for convention in ("vu", "uv"):
                d, _ = disparity(points, uv, convention)
                ok = declared_mask & np.isfinite(d) & np.isfinite(nd)
                row[f"norm_D_recompute_{convention}_n"] = int(ok.sum())
                row[f"norm_D_recompute_{convention}_maxdiff"] = float(np.max(np.abs(d[ok]-nd[ok]))) if ok.any() else np.nan
            row["norm_D_center_saved_absmax"] = float(np.nanmax(np.abs(nd[:, center])))
            row["norm_D_center_valid_count"] = int(declared_mask[:, center].sum())
    row["curve_model"] = "D=a/(Z+b)+c; a has depth_mm*pixel/view-step, b depth_mm, c pixel/view-step IF input Z is mm"
    return row


def legacy_with_ids(im, refs, folds):
    """Exact old global-pool algorithm with row indices added only for auditing."""
    pool = np.arange(len(im))
    center = im[:, :, C.CENTER_LOCAL]
    result = {}
    for key in sorted(folds):
        xy = refs[(folds[key], key)]["xy"]
        cost = np.linalg.norm(center[pool, None, :]-xy[None, :, :], axis=2)
        cost[~np.isfinite(cost)] = 1e6
        rr, cc = linear_sum_assignment(cost)
        ok = cost[rr, cc] <= F.MATCH_TOL_PX
        rr, cc = rr[ok], cc[ok]
        if not len(rr):
            continue
        index = np.argsort(cc)
        result[key] = dict(rows=pool[rr[index]], ref_idx=cc[index])
        keep = np.ones(len(pool), bool)
        keep[rr] = False
        pool = pool[keep]
    return result


def to_u8(image):
    if image.dtype == np.uint8:
        return image
    image = image.astype(float)
    lo, hi = np.percentile(image[np.isfinite(image)], [.5, 99.5])
    return np.clip((image-lo)*255/max(hi-lo, 1e-12), 0, 255).astype(np.uint8)


def image_binding(path, pts, center_page):
    if not Path(path).exists():
        return dict(status="source_image_missing")
    try:
        with tifffile.TiffFile(path) as tf:
            gray = to_u8(tf.pages[center_page-1].asarray())
        ok, corners = cv2.findChessboardCornersSB(gray, (11, 8),
                                                 flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE)
        algorithm = "OpenCV_SB_exhaustive"
        if not ok:
            ok, corners = cv2.findChessboardCorners(gray, (11, 8),
                                                    flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
            algorithm = "OpenCV_classic_adaptive"
            if ok:
                corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                                          (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4))
        if not ok:
            return dict(status="independent_center_detection_failed")
        xy = corners.reshape(-1, 2)+1  # Four named primary MATLAB chains.
        cost = np.linalg.norm(pts[:, None, :]-xy[None, :, :], axis=2)
        cost[~np.isfinite(cost)] = 1e6
        rr, cc = linear_sum_assignment(cost)
        dd = cost[rr, cc]
        return dict(status="independently_redetected_named_source", algorithm=algorithm, n=len(dd),
                    match_median_px=float(np.median(dd)), match_p95_px=float(np.percentile(dd, 95)),
                    match_max_px=float(dd.max()))
    except Exception as exc:
        return dict(status="source_image_read_or_detection_error", error=repr(exc))


def check_main(ds, observations, out, images=True):
    cfg = F.FAMILIES[ds]
    mat = load_mat(Path(cfg["field_cal"]))
    im = np.asarray(mat["impts2d_valid"], float)
    paths = texts(mat["valid_files_path"])
    center = int(np.flatnonzero((np.asarray(mat["uv_offsets"]) == 0).all(1))[0])
    assert center == C.CENTER_LOCAL
    entry = next(d for d in observations["datasets"] if d["dataset"] == ds)
    source_by_file = {npath(p["sourceFile"]): p for p in entry["poses"]}
    # Source identities select the prefix BEFORE any position or depth matching.
    count = 0
    while count < len(paths) and npath(paths[count]) in source_by_file:
        count += 1
    assert count > 0
    assert not any(npath(p) in source_by_file for p in paths[count:]), "noncontiguous_primary_sources"
    assert count*88 <= len(im)
    full_bindings, row_by_file = [], {}
    for i, path in enumerate(paths[:count]):
        pts = im[i*88:(i+1)*88]
        source = source_by_file[npath(path)]
        xy = np.asarray(source["imagePointsMatlabXY"], float)
        assert len(xy) == 88, (ds, path, len(xy))
        cost = np.linalg.norm(pts[:, :, center][:, None, :]-xy[None, :, :], axis=2)
        cost[~np.isfinite(cost)] = 1e6
        rr, cc = linear_sum_assignment(cost)
        assert cost[rr, cc].max() < 1e-7, (ds, path, cost[rr, cc].max())
        row_by_file[npath(path)] = np.arange(i*88, (i+1)*88)
        record = dict(dataset=ds, valid_file_index=i, source_file=path, key=source["slKey"],
                      row_start_0based=i*88, row_stop_exclusive=(i+1)*88,
                      source_corner_count=88, source_center_anchor_max_px=float(cost[rr, cc].max()),
                      source_mapping_status=source.get("sourceMappingStatus"))
        if images:
            record["source_image_check"] = image_binding(path, pts[:, :, center],
                                                        int(np.asarray(mat["viewidxs"]).ravel()[center]))
        full_bindings.append(record)
    C.DATASET, C.DEPTH_GATE = ds, cfg["depth_gate"]
    refs, folds, sanity = C.load_references(F.MODELS.format(ds=ds), F.OBS, F.SL_DIR.format(ds=ds))
    strict = {}
    source_by_key = {p["slKey"]: p for p in entry["poses"]}
    for key in sorted(folds):
        source = source_by_key[key]
        rows = row_by_file.get(npath(source["sourceFile"]))
        if rows is None:
            continue
        xy = refs[(folds[key], key)]["xy"]
        cost = np.linalg.norm(im[rows, :, center][:, None, :]-xy[None, :, :], axis=2)
        cost[~np.isfinite(cost)] = 1e6
        rr, cc = linear_sum_assignment(cost)
        ok = cost[rr, cc] <= F.MATCH_TOL_PX
        rr, cc = rr[ok], cc[ok]
        order = np.argsort(cc)
        strict[key] = dict(rows=rows[rr[order]], ref_idx=cc[order],
                           anchor_max_px=float(cost[rr, cc].max()) if len(rr) else np.nan,
                           n_ref=len(xy))
    legacy = legacy_with_ids(im, refs, folds)
    # Independent replay anchor: adding row IDs must not change the old function.
    original, _, _ = F.pair_rows_to_frames(im, refs, folds)
    original = {f["key"]: f for f in original}
    assert set(original) == set(legacy)
    for key in legacy:
        assert np.array_equal(original[key]["ref_idx"], legacy[key]["ref_idx"])
        assert np.array_equal(original[key]["pts"], im[legacy[key]["rows"]], equal_nan=True)
    rows, pointrows = [], []
    for key in sorted(set(folds) | set(strict) | set(legacy)):
        ss, ll = strict.get(key), legacy.get(key)
        both = ss is not None and ll is not None
        same_refs = both and np.array_equal(ss["ref_idx"], ll["ref_idx"])
        same_rows = same_refs and np.array_equal(ss["rows"], ll["rows"])
        values_same = same_refs and np.array_equal(im[ss["rows"]], im[ll["rows"]], equal_nan=True)
        rows.append(dict(dataset=ds, key=key, fold=folds[key], n_strict=len(ss["rows"]) if ss else 0,
                         n_legacy=len(ll["rows"]) if ll else 0,
                         n_ref_SL_valid=int(np.asarray(refs[(folds[key], key)]["valid_mask"]).sum()),
                         strict_center_max_px=ss["anchor_max_px"] if ss else np.nan,
                         same_reference_corner_indices=bool(same_refs), same_mat_row_ids=bool(same_rows),
                         same_all_view_point_values=bool(values_same),
                         status="both_missing_coverage_loss" if ss is None and ll is None else
                                "identical" if same_rows and values_same else "mismatch_requires_recompute"))
        if same_refs:
            for j, ci in enumerate(ss["ref_idx"]):
                pointrows.append(dict(dataset=ds, key=key, ref_corner_index=int(ci),
                                      strict_mat_row=int(ss["rows"][j]), legacy_mat_row=int(ll["rows"][j]),
                                      same_mat_row=bool(ss["rows"][j] == ll["rows"][j])))
    table = pd.DataFrame(rows)
    if len(im) > count*88:
        unresolved = dict(trailing_files=paths[count:], trailing_rows=len(im)-count*88,
                          reason="Variable per-file corner counts are not stored; no total/88 guessing")
    else:
        unresolved = dict(trailing_files=[], trailing_rows=0, reason=None)
    result = dict(dataset=ds, field_mat=cfg["field_cal"], primary_files_bound=count,
                  primary_rows_bound=count*88, total_observer_rows=len(im), total_valid_files=len(paths),
                  source_center_anchor_max_px=max(r["source_center_anchor_max_px"] for r in full_bindings),
                  n_roster=len(folds), n_strict_frames=len(strict), n_strict_corners=sum(len(x["rows"]) for x in strict.values()),
                  n_mismatch_frames=int((table.status == "mismatch_requires_recompute").sum()),
                  n_both_missing_frames=int((table.status == "both_missing_coverage_loss").sum()),
                  scientific_inputs_identical=bool(not (table.status == "mismatch_requires_recompute").any()),
                  reference_sanity=sanity, unresolved_tail=unresolved,
                  source_image_status_counts=dict(pd.Series([r.get("source_image_check", {}).get("status", "not_requested")
                                                               for r in full_bindings]).value_counts()))
    root_coef = Path(cfg["field_cal"]).parent.parent / "coef.mat"
    asset_coef = Path(cfg["field_cal"]).parent / "coef.mat"
    if root_coef.exists() and asset_coef.exists():
        co_root, co_asset = sio.loadmat(root_coef), sio.loadmat(asset_coef)
        result["root_vs_asset_coef"] = dict(root=str(root_coef), field_asset=str(asset_coef),
             root_values={k: float(np.asarray(co_root[k]).ravel()[0]) for k in ("a", "b", "c")},
             asset_values={k: float(np.asarray(co_asset[k]).ravel()[0]) for k in ("a", "b", "c")},
             relative_A_difference=float(np.asarray(co_root["a"]).ravel()[0] / np.asarray(co_asset["a"]).ravel()[0]-1))
    write_json(out / f"{ds}_strict_source_boundaries.json", full_bindings)
    return result, rows, pointrows


def ubuntu_numeric_copies(out):
    source_root = RUNS_ROOT / 'calibration/20261009_deploy_history_validation'
    results = []
    for name in H.ASSETS:
        path = source_root / name / "observations.npz"
        if not path.exists():
            results.append(dict(name=name, status="numeric_copy_missing"))
            continue
        a = np.load(path)
        pts, uv = a["impts2d_valid"], a["uv_offsets"].astype(float)
        d, center = disparity(pts, uv, "vu")
        nd = a["norm_disparitys"].reshape(len(uv), -1).T
        mask = a["norm_disparitys_valid"].reshape(len(uv), -1).T.astype(bool)
        ok = mask & np.isfinite(d) & np.isfinite(nd)
        # E28 binding enumerates 0/1 pixel base and row/column using only saved
        # camera poses/reprojection, not metric-depth or field performance.
        loaded = H.load(name, source_root)
        result = dict(name=name, path=str(path), source=json.loads((path.parent / "source.json").read_text(encoding="utf-8")),
                      n_frames=len(a["files"]), n_rows=len(pts), n_views=len(uv), center_local_0based=center,
                      norm_D_maxdiff=float(np.max(np.abs(d[ok]-nd[ok]))),
                      pose_binding=loaded["binding"], all_pose_binding_candidates=loaded["binding_candidates"],
                      fieldoffset_gauge_status="fieldoffset_not_retained_in_numeric_copy",
                      curve_coefficients_status="a_b_c_not_retained_in_numeric_copy")
        if name == "ubuntu_0916":
            staging = Path("D:/LFdisp_0916_staging/field_calibration_pnp_105mm_20260916.mat")
            if staging.exists():
                sm = load_mat(staging)
                result["staging_impts_exact_same"] = bool(np.array_equal(sm["impts2d_valid"], pts, equal_nan=True))
                result["staging_uv_index_base"] = int(np.asarray(sm["uv_index_base"]).ravel()[0])
        results.append(result)
    write_json(out / "ubuntu_numeric_copy_checks.json", results)
    return results


def synthetic():
    uv = np.array([[-2, 0], [0, -2], [0, 0], [0, 2], [2, 0]], float)
    expected = np.array([-1.3, .2, 2.1])
    center = np.array([[100., 200.], [250., 120.], [30., 75.]])
    points = center[:, :, None] + expected[:, None, None]*uv[:, ::-1].T[None, :, :]
    d, ci = disparity(points, uv)
    delta = float(np.max(np.abs(d[:, np.arange(5) != ci]-expected[:, None])))
    assert delta < 1e-12
    return dict(known_pixel_per_view_step_anchor_maxdiff=delta,
                center_nan_by_definition=bool(np.isnan(d[:, ci]).all()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RUNS_ROOT / 'calibration/20261009_historical_field_asset_identity')
    ap.add_argument("--skip-images", action="store_true")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    write_json(out / "synthetic_unit_anchor.json", synthetic())
    candidates = candidate_paths()
    assets = []
    for path, sources in sorted(candidates.items()):
        row = inspect_asset(Path(path), sources)
        assets.append(row)
    write_json(out / "asset_manifest.json", assets)
    flat = []
    for row in assets:
        rr = {k: v for k, v in row.items() if not isinstance(v, (list, dict))}
        for key in ("image_size_hw", "center_uvs", "page_layout_exact_candidates", "fieldoffset_shape"):
            rr[key] = json.dumps(clean(row.get(key)))
        for key in ("a", "b", "c"):
            for stat, val in row.get(key, {}).items():
                rr[f"{key}_{stat}"] = json.dumps(val) if isinstance(val, list) else val
        flat.append(rr)
    pd.DataFrame(flat).to_csv(out / "asset_coordinate_summary.csv", index=False)
    observations = json.loads((ROOT / F.OBS).read_text(encoding="utf-8"))
    main_results, rows, pointrows = [], [], []
    for ds in MAIN:
        result, records, points = check_main(ds, observations, out, images=not args.skip_images)
        main_results.append(result); rows.extend(records); pointrows.extend(points)
        print(ds, result["n_strict_frames"], result["n_strict_corners"],
              "mismatches", result["n_mismatch_frames"], "source frames", result["primary_files_bound"], flush=True)
    pd.DataFrame(rows).to_csv(out / "main_chain_identity_per_frame.csv", index=False)
    pd.DataFrame(pointrows).to_csv(out / "main_chain_identity_per_point.csv", index=False)
    write_json(out / "main_chain_results.json", main_results)
    ubuntu = ubuntu_numeric_copies(out)
    summary = dict(candidate_paths=len(assets), status_counts=pd.Series([a["status"] for a in assets]).value_counts().to_dict(),
                   main_chain_results=main_results, ubuntu_numeric_copies=ubuntu,
                   every_main_scientific_input_identical=all(r["scientific_inputs_identical"] for r in main_results),
                   original_generic_pairing_file_modified=False, production_assets_modified=False)
    write_json(out / "summary.json", summary)
    print(json.dumps(clean({k:v for k, v in summary.items() if k not in ("main_chain_results", "ubuntu_numeric_copies")})), flush=True)


if __name__ == "__main__":
    main()
