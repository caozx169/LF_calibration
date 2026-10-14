"""E29: sampling sensitivity and frame-held-out residual templates, all cached SL.

Sources are read-only. Plane residuals do not measure an absolute Z zero point.
Native-observation duplicate clusters keep copies out of opposing CV folds.
Both board/sensor templates use 3 quadratic terms, ridge fixed before execution,
and the same >=3-training-frame spatial support mask. Unknown boards stay unknown.
"""
from __future__ import annotations

from configs.contracts import resolve_runtime_path

from configs.contracts import RUNS_ROOT

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from scipy.stats import spearmanr, wilcoxon

import scripts.calibration_validation.common.sl_sampling_residual_attribution as B

ROOT = Path(__file__).resolve().parents[3]
SLROOT = RUNS_ROOT / 'calibration/20260930_all_sl'
DUPS = ROOT / "docs/calibration/experiments/20260930_all_sl_datasets/source_duplicates.json"
MIN_GROUP_FRAMES = 8
MIN_SUPPORT_FRAMES = 3
N_GRID = 4
RIDGE_RELATIVE = 1e-3
STRATEGIES = ("S0", "S1", "S2")
SAMPLE_SCHEMA = 2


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


def write_json(path, value):
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2), encoding="utf-8")


def q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return dict(n=len(x), mean=np.mean(x), median=np.median(x),
                p05=np.percentile(x, 5), p95=np.percentile(x, 95),
                min=np.min(x), max=np.max(x)) if len(x) else dict(n=0)


def normpath(s):
    return str(s).replace("\\", "/").lower()


class Union:
    def __init__(self):
        self.p = {}

    def find(self, x):
        if x not in self.p:
            self.p[x] = x
        if self.p[x] != x:
            self.p[x] = self.find(self.p[x])
        return self.p[x]

    def join(self, a, b):
        aa, bb = self.find(a), self.find(b)
        if aa != bb:
            self.p[max(aa, bb)] = min(aa, bb)


def eligible(s):
    return (s.get("detected", False) and s.get("output_npz") and
            s.get("measurement_status") not in
            ("detector_false_positive", "non_checkerboard_target", "unmatched_partial_grid"))


def collect():
    union = Union()
    duplicate_manifest = json.loads(DUPS.read_text(encoding="utf-8"))
    for cluster in duplicate_manifest.get("equivalent_observation_clusters", []):
        members = cluster.get("members", [])
        if not members:
            continue
        first = normpath(members[0]["gray"])
        for member in members:
            union.join(first, normpath(member["gray"]))
    groups, frames = {}, []
    by_fingerprint = {}
    for manifest in sorted(SLROOT.glob("*/sl_native/summary.json")):
        ds = manifest.parent.parent.name
        doc = json.loads(manifest.read_text(encoding="utf-8"))
        for s in doc["samples"]:
            group = f"{ds}/{s['key'].split('/')[0]}"
            g = groups.setdefault(group, dict(group_id=group, dataset=ds, attempted=0,
                                             eligible=0, status_counts=Counter()))
            g["attempted"] += 1
            status = s.get("measurement_status") or ("detected_unspecified" if s.get("detected") else "not_detected")
            g["status_counts"][status] += 1
            if not eligible(s):
                continue
            path = Path(resolve_runtime_path(s["output_npz"]))
            if not path.exists():
                g["status_counts"]["eligible_npz_missing"] += 1
                continue
            with np.load(path) as z:
                f = dict(group=group, dataset=ds, key=s["key"], npz=str(path),
                         gray=str(s["gray_path"]), xyz_paths=s.get("xyz_paths", []),
                         xy=z["pixel_xy"].copy(), rc=z["row_col"].astype(int),
                         pattern=tuple(map(int, z["pattern_rc"])),
                         samples={"S0": z["xyz_cache_observed"].copy()},
                         invalid=z["local_invalid_fraction_5x5"].copy(),
                         zspan=z["local_z_span_5x5"].copy(),
                         saved_plane_residual=z["plane_signed_residual"].copy(),
                         detector=s.get("detector"), measurement_status=status)
            payload = f["xy"].tobytes() + np.nan_to_num(f["samples"]["S0"]).tobytes()
            f["fingerprint"] = hashlib.sha256(payload).hexdigest()
            gray = normpath(f["gray"])
            union.find(gray)
            if f["fingerprint"] in by_fingerprint:
                union.join(gray, by_fingerprint[f["fingerprint"]])
            by_fingerprint[f["fingerprint"]] = gray
            frames.append(f)
            g["eligible"] += 1
    # Final cluster representatives must be computed after all unions.
    for f in frames:
        f["capture_cluster"] = union.find(normpath(f["gray"]))
        f["obs_id"] = hashlib.sha256(f["capture_cluster"].encode()).hexdigest()[:20]
    return groups, frames, duplicate_manifest


def plane(points):
    good = np.isfinite(points).all(1)
    residual = np.full(len(points), np.nan)
    if good.sum() < 3:
        return np.full(3, np.nan), np.full(3, np.nan), residual
    center = points[good].mean(0)
    _, _, vh = np.linalg.svd(points[good]-center, full_matrices=False)
    normal = vh[-1]
    if normal[2] < 0:
        normal = -normal
    residual[good] = (points[good]-center) @ normal
    return center, normal, residual


def metrics(points, rc, pattern, fixed_mask=None):
    pts = points.copy()
    if fixed_mask is not None:
        pts[~fixed_mask] = np.nan
    nr, nc = pattern
    lut = {tuple(k): pts[i] for i, k in enumerate(rc)}
    hh, vv, rr, cc = [], [], [], []
    for (r, c), p in lut.items():
        for key, arr in (((r, c+1), hh), ((r+1, c), vv)):
            if key in lut and np.isfinite(p).all() and np.isfinite(lut[key]).all():
                arr.append(np.linalg.norm(lut[key]-p))
    for r in range(nr):
        a, b = lut.get((r, 0)), lut.get((r, nc-1))
        if a is not None and b is not None and np.isfinite([a, b]).all():
            rr.append(np.linalg.norm(b-a))
    for c in range(nc):
        a, b = lut.get((0, c)), lut.get((nr-1, c))
        if a is not None and b is not None and np.isfinite([a, b]).all():
            cc.append(np.linalg.norm(b-a))
    center, normal, residual = plane(pts)
    finite = np.isfinite(residual)
    hmed = np.median(hh) if hh else np.nan
    vmed = np.median(vv) if vv else np.nan
    return dict(n_points=int(finite.sum()), n_h=len(hh), n_v=len(vv),
                pitch_mm=float(np.median(hh+vv)) if hh or vv else np.nan,
                pitch_h_mm=hmed, pitch_v_mm=vmed, hv_ratio=hmed/vmed,
                row_span_mm=float(np.median(rr)) if rr else np.nan,
                col_span_mm=float(np.median(cc)) if cc else np.nan,
                row_per_interval_mm=float(np.median(rr)/(nc-1)) if rr else np.nan,
                col_per_interval_mm=float(np.median(cc)/(nr-1)) if cc else np.nan,
                plane_rms_mm=float(np.sqrt(np.nanmean(residual**2))) if finite.any() else np.nan,
                depth_mm=float(np.nanmean(pts[:, 2])),
                tilt_deg=float(np.degrees(np.arccos(np.clip(normal[2], -1, 1))))
                if np.isfinite(normal).all() else np.nan), (center, normal, residual)


def load_dense(f):
    if len(f["xyz_paths"]) != 3:
        return None
    try:
        xyz = np.stack([tifffile.imread(resolve_runtime_path(p)) for p in f["xyz_paths"]], axis=-1).astype(float)
    except Exception as exc:
        f["dense_error"] = repr(exc)
        return None
    valid = np.isfinite(xyz).all(-1) & (xyz[..., 2] > 0)
    valid &= ~((xyz[..., 0] == 0) & (xyz[..., 1] == 0) & (xyz[..., 2] == 1500))
    valid &= ~(xyz == 0).all(-1)
    return xyz, valid


def corrected_affine11(xyz, valid, xy):
    """E06 window/rules with consistent WLS: sqrt(W) A and sqrt(W) B."""
    h, w = xyz.shape[:2]
    output = np.full((len(xy), 3), np.nan)
    flags = np.array(["ok"]*len(xy), dtype=object)
    for i, (x, y) in enumerate(xy):
        if not np.isfinite([x, y]).all():
            flags[i] = "corner_xy_nonfinite"
            continue
        xi, yi = int(np.floor(x)), int(np.floor(y))
        if not (0 <= xi < w-1 and 0 <= yi < h-1):
            flags[i] = "corner_at_border"
            continue
        ys, xs = slice(max(0, yi-5), min(h, yi+6)), slice(max(0, xi-5), min(w, xi+6))
        yy, xx = np.mgrid[ys, xs]
        pm = valid[ys, xs]
        if pm.sum() < B.AFFINE_MIN_VALID:
            flags[i] = "insufficient_valid_in_11x11"
            continue
        A = np.column_stack((xx[pm]-x, yy[pm]-y, np.ones(pm.sum())))
        values = xyz[ys, xs][pm]
        coef = np.linalg.lstsq(A, values, rcond=None)[0]
        for _ in range(2):
            rs = np.linalg.norm(values-A @ coef, axis=1)
            scale = np.median(rs)*1.4826+1e-9
            weight = np.minimum(1., 2.5*scale / np.maximum(rs, 1e-9))
            sqrt_w = np.sqrt(weight)[:, None]
            coef = np.linalg.lstsq(A*sqrt_w, values*sqrt_w, rcond=None)[0]
        rms = float(np.sqrt(np.median(np.sum((values-A @ coef)**2, axis=1))))
        if rms > B.AFFINE_RMS_FAIL_MM:
            flags[i] = "mixed_depth_window_rms_gt_1mm"
            continue
        output[i] = coef[2]
    return output, flags.astype(str)


def source_signature(f):
    # Identity stays the recorded path; the stat comes from where the file lives now.
    return [(normpath(p), resolve_runtime_path(p).stat().st_size, resolve_runtime_path(p).stat().st_mtime_ns)
            for p in f["xyz_paths"]]


def sampling_synthetic_anchors():
    rng = np.random.default_rng(20261009)
    A = np.column_stack((rng.normal(size=(30, 2)), np.ones(30)))
    values = rng.normal(size=(30, 3))+np.array([100., -50., 1000.])
    weights = np.linspace(.1, 1., len(A))
    got = np.linalg.lstsq(A*np.sqrt(weights)[:, None], values*np.sqrt(weights)[:, None], rcond=None)[0]
    exact = np.linalg.solve(A.T @ (weights[:, None]*A), A.T @ (weights[:, None]*values))
    old = np.linalg.solve(A.T @ (weights[:, None]*A), A.T @ (weights[:, None]**2*values))
    yy, xx = np.mgrid[:21, :21]
    xyz = np.stack((xx.astype(float), yy.astype(float), 100+.01*xx+.02*yy), axis=-1)
    xyz[10, 10, 2] += .3
    xy = np.array([[x+.3, y+.2] for y in (5, 7, 9, 11, 13) for x in (5, 7, 9, 11, 13)])
    valid = np.ones(xyz.shape[:2], bool)
    shift = np.array([37., -26., 1000.])
    ca, fa = corrected_affine11(xyz, valid, xy)
    cb, fb = corrected_affine11(xyz+shift, valid, xy)
    la = B.sample_strategies(xyz, valid, xy)[0]["S2_affine11"]
    lb = B.sample_strategies(xyz+shift, valid, xy)[0]["S2_affine11"]
    rc = np.stack(np.unravel_index(np.arange(25), (5, 5)), axis=-1)
    ma, _ = metrics(ca, rc, (5, 5))
    mb, _ = metrics(cb, rc, (5, 5))
    mla, _ = metrics(la, rc, (5, 5))
    mlb, _ = metrics(lb, rc, (5, 5))
    common = np.isfinite(la).all(1) & np.isfinite(lb).all(1)
    result = dict(nonuniform_weight_direct_solve_maxdiff=float(np.max(np.abs(got-exact))),
        legacy_nonuniform_weight_direct_solve_maxdiff=float(np.max(np.abs(old-exact))),
        corrected_translation_equivariance_maxdiff=float(np.max(np.abs(cb-ca-shift))),
        corrected_translation_valid_mask_equal=bool(np.array_equal(fa, fb)),
        corrected_grid_pitch_delta_mm=mb["pitch_mm"]-ma["pitch_mm"],
        corrected_plane_rms_delta_mm=mb["plane_rms_mm"]-ma["plane_rms_mm"],
        legacy_translation_max_error_mm=float(np.max(np.abs(lb[common]-la[common]-shift))) if common.any() else np.nan,
        legacy_valid_original=int(np.isfinite(la).all(1).sum()),
        legacy_valid_translated=int(np.isfinite(lb).all(1).sum()),
        legacy_grid_pitch_delta_mm=mlb["pitch_mm"]-mla["pitch_mm"],
        legacy_plane_rms_delta_mm=mlb["plane_rms_mm"]-mla["plane_rms_mm"])
    assert result["nonuniform_weight_direct_solve_maxdiff"] < 1e-9
    assert result["corrected_translation_equivariance_maxdiff"] < 1e-8
    assert abs(result["corrected_grid_pitch_delta_mm"]) < 1e-8
    assert abs(result["corrected_plane_rms_delta_mm"]) < 1e-8
    return result


def resample(frames, out):
    sampledir = out / "samples"
    sampledir.mkdir(exist_ok=True)
    by_fp = defaultdict(list)
    for f in frames:
        by_fp[f["fingerprint"]].append(f)
    records, start = [], time.time()
    for k, (fp, members) in enumerate(by_fp.items()):
        f = members[0]
        path = sampledir / f"{fp}.npz"
        # Cache is isolated E29 output, keyed by source corner observations.
        signature = json.dumps(source_signature(f))
        schema = 0
        if path.exists():
            with np.load(path) as z:
                wh = tuple(map(int, z["image_hw"]))
                fresh = z["S0_recomputed"].copy()
                s1, s2 = z["S1"].copy(), z["S2"].copy()
                flags1, flags2 = z["flags1"].astype(str), z["flags2"].astype(str)
                schema = int(z["schema"]) if "schema" in z else 0
                if schema == SAMPLE_SCHEMA and str(z["source_signature"]) != signature:
                    schema = -1
                legacy = z["S2_legacy"].copy() if "S2_legacy" in z else s2.copy()
                flags_legacy = z["flags_legacy"].astype(str) if "flags_legacy" in z else flags2.copy()
        if schema != SAMPLE_SCHEMA:
            dense = load_dense(f)
            if dense is None:
                for m in members:
                    m["sampling_status"] = "native_dense_unavailable"
                    m["image_hw"] = None
                continue
            xyz, valid = dense
            wh = xyz.shape[:2]
            if not path.exists() or schema == -1:
                samples, fail = B.sample_strategies(xyz, valid, f["xy"])
                fresh, s1, legacy = [samples[s] for s in ("S0_bilinear", "S1_nearest3x3", "S2_affine11")]
                flags1, flags_legacy = fail["S1_nearest3x3"].astype(str), fail["S2_affine11"].astype(str)
            s2, flags2 = corrected_affine11(xyz, valid, f["xy"])
            np.savez_compressed(path, schema=SAMPLE_SCHEMA, source_signature=signature,
                                image_hw=wh, S0_recomputed=fresh, S1=s1, S2=s2, S2_legacy=legacy,
                                flags1=flags1, flags2=flags2, flags_legacy=flags_legacy)
            del xyz, valid, dense
        stored = f["samples"]["S0"]
        common = np.isfinite(stored).all(1) & np.isfinite(fresh).all(1)
        anchor = np.max(np.abs(stored[common]-fresh[common])) if common.any() else np.nan
        mismatch = int(np.sum(np.isfinite(stored).all(1) != np.isfinite(fresh).all(1)))
        for m in members:
            m["samples"]["S1"], m["samples"]["S2"] = s1, s2
            m["samples"]["S2_legacy"] = legacy
            m["image_hw"] = wh
            m["sampling_status"] = "resampled" if anchor < 1e-9 and not mismatch else "S0_source_drift"
            m["s0_anchor"] = float(anchor)
            m["s0_support_mismatch"] = mismatch
        records.append(dict(fingerprint=fp, n_records=len(members), representative=f["group"]+":"+f["key"],
                            image_h=wh[0], image_w=wh[1], s0_anchor=anchor,
                            s0_support_mismatch=mismatch,
                            n_S0=int(np.isfinite(stored).all(1).sum()),
                            n_S1=int(np.isfinite(s1).all(1).sum()),
                            n_S2=int(np.isfinite(s2).all(1).sum()),
                            n_S2_legacy=int(np.isfinite(legacy).all(1).sum()),
                            failures_S1=dict(Counter(flags1)), failures_S2=dict(Counter(flags2)),
                            failures_S2_legacy=dict(Counter(flags_legacy))))
        if k % 20 == 0 or k == len(by_fp)-1:
            print(f"sampling {k+1}/{len(by_fp)} unique corner observations, {time.time()-start:.0f}s", flush=True)
    return records


def spatial_cells(u, v):
    ix = np.clip(np.floor((np.nan_to_num(u)+1)*.5*N_GRID), 0, N_GRID-1).astype(int)
    iy = np.clip(np.floor((np.nan_to_num(v)+1)*.5*N_GRID), 0, N_GRID-1).astype(int)
    return iy*N_GRID+ix


def quad(u, v):
    return np.column_stack((u*u, u*v, v*v))


def project_nuisance(X, Z):
    return X - Z @ np.linalg.lstsq(Z, X, rcond=None)[0]


def template_inputs(f, reference_basis):
    points, rc = f["samples"]["S0"], f["rc"].copy()
    nr, nc = f["pattern"]
    ec, er = B.grid_basis(points, rc, f["pattern"])
    ec_ref, er_ref = reference_basis
    flip = np.isfinite(ec).all() and np.isfinite(ec_ref).all() and ec @ ec_ref < 0
    if flip:
        rc = np.column_stack((nr-1-rc[:, 0], nc-1-rc[:, 1]))
        ec, er = -ec, -er
    orientation = bool(np.isfinite(ec).all() and np.isfinite(er).all() and
                       ec @ ec_ref > 0 and er @ er_ref > 0)
    center, normal, resid = plane(points)
    valid = np.isfinite(points).all(1) & np.isfinite(f["xy"]).all(1)
    if valid.sum() < 8 or f.get("image_hw") is None:
        return None
    u, v = 2*rc[:, 1]/max(1, nc-1)-1, 2*rc[:, 0]/max(1, nr-1)-1
    h, w = f["image_hw"]
    sx, sy = 2*f["xy"][:, 0]/(w-1)-1, 2*f["xy"][:, 1]/(h-1)-1
    # Remove plane gauge using measured in-plane coordinates, independently per frame.
    ref_axis = np.array([1., 0., 0.]) if abs(normal[0]) < .9 else np.array([0., 1., 0.])
    e1 = np.cross(normal, ref_axis)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    pos = points[valid]-center
    nuisance = np.column_stack((np.ones(valid.sum()), pos @ e1, pos @ e2))
    xb, xs = np.full((len(points), 3), np.nan), np.full((len(points), 3), np.nan)
    xb[valid] = project_nuisance(quad(u[valid], v[valid]), nuisance)
    xs[valid] = project_nuisance(quad(sx[valid], sy[valid]), nuisance)
    yy = np.full(len(points), np.nan)
    yy[valid] = project_nuisance(resid[valid, None], nuisance).ravel()
    return dict(key=f["key"], obs_id=f["obs_id"], xb=xb, xs=xs, y=yy, valid=valid,
                bc=spatial_cells(u, v), sc=spatial_cells(sx, sy),
                flip180=bool(flip), orientation_ok=orientation, frame=f)


def ridge_fit(X, y, frame_weights):
    XX, yy = X*frame_weights[:, None]**.5, y*frame_weights**.5
    gram = XX.T @ XX
    lam = RIDGE_RELATIVE*np.trace(gram)/max(1, X.shape[1])
    coef = np.linalg.solve(gram+lam*np.eye(X.shape[1]), XX.T @ yy)
    return coef, float(np.linalg.cond(gram)), int(np.linalg.matrix_rank(XX))


def paired_stats(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    d = a[m]-b[m]
    return dict(n_frames=len(d), mean_delta=np.mean(d) if len(d) else np.nan,
                median_delta=np.median(d) if len(d) else np.nan,
                wins=int((d < 0).sum()),
                wilcoxon_p=float(wilcoxon(d).pvalue) if len(d) >= 8 and np.any(d) else np.nan)


def cv_group(group, frames):
    patterns = Counter(f["pattern"] for f in frames)
    # One pattern stratum at a time, without pitch-based good-result filtering.
    rows, fitrows, supportrows, summaries = [], [], [], []
    for pattern in sorted(patterns):
        chosen = [f for f in frames if f["pattern"] == pattern]
        unique = {}
        for f in sorted(chosen, key=lambda a: a["key"]):
            unique.setdefault(f["obs_id"], f)
        chosen = list(unique.values())
        status = dict(group_id=group, pattern_rc=list(pattern), n_records=patterns[pattern],
                      n_unique_frames=len(chosen))
        if len(chosen) < MIN_GROUP_FRAMES:
            status["status"] = "fewer_than_8_unique_frames"
            summaries.append(status)
            continue
        refbasis = B.grid_basis(chosen[0]["samples"]["S0"], chosen[0]["rc"], pattern)
        prepared = [template_inputs(f, refbasis) for f in chosen]
        prepared = [p for p in prepared if p is not None]
        if len(prepared) < MIN_GROUP_FRAMES:
            status["status"] = "insufficient_valid_points_or_sensor_domain"
            summaries.append(status)
            continue
        order = sorted(p["obs_id"] for p in prepared)
        fold_of = {key: i % 5 for i, key in enumerate(order)}
        for fold in range(5):
            train = [p for p in prepared if fold_of[p["obs_id"]] != fold]
            tests = [p for p in prepared if fold_of[p["obs_id"]] == fold]
            sb, ss = np.zeros(N_GRID*N_GRID, int), np.zeros(N_GRID*N_GRID, int)
            for p in train:
                sb[np.unique(p["bc"][p["valid"]])] += 1
                ss[np.unique(p["sc"][p["valid"]])] += 1
            for cell in range(N_GRID*N_GRID):
                supportrows.append(dict(group_id=group, pattern=str(pattern), fold=fold,
                                        cell=cell, board_train_frames=int(sb[cell]),
                                        sensor_train_frames=int(ss[cell])))
            Xb, Xs, Y, W = [], [], [], []
            for p in train:
                m = p["valid"] & (sb[p["bc"]] >= MIN_SUPPORT_FRAMES) & (ss[p["sc"]] >= MIN_SUPPORT_FRAMES)
                if not m.any():
                    continue
                Xb.append(p["xb"][m]); Xs.append(p["xs"][m]); Y.append(p["y"][m])
                W.append(np.full(m.sum(), 1/m.sum()))
            if not Y or sum(len(y) for y in Y) < 12:
                continue
            Xb, Xs, Y, W = map(np.concatenate, (Xb, Xs, Y, W))
            fits = {}
            for name, X in (("board", Xb), ("sensor", Xs), ("both", np.column_stack((Xb, Xs)))):
                coef, cond, rank = ridge_fit(X, Y, W)
                fits[name] = coef
                fitrows.append(dict(group_id=group, pattern=str(pattern), fold=fold, model=name,
                                    train_frames=len(train), train_points=len(Y), n_params=X.shape[1],
                                    ridge_relative=RIDGE_RELATIVE, gram_condition=cond, design_rank=rank,
                                    coefficients=json.dumps(coef.tolist())))
            for p in tests:
                m = p["valid"]
                support = m & (sb[p["bc"]] >= MIN_SUPPORT_FRAMES) & (ss[p["sc"]] >= MIN_SUPPORT_FRAMES)
                predictions = dict(board=p["xb"] @ fits["board"], sensor=p["xs"] @ fits["sensor"],
                                   both=np.column_stack((p["xb"], p["xs"])) @ fits["both"])
                for name in ("board", "sensor", "both"):
                    # Unknown-support regions fall back to the uncorrected zero template.
                    predictions[name][~support] = 0
                for name in ("raw", "board", "sensor", "both"):
                    err = p["y"] if name == "raw" else p["y"]-predictions[name]
                    rows.append(dict(group_id=group, pattern=str(pattern), key=p["key"], obs_id=p["obs_id"],
                                     fold=fold, model=name, n_all=int(m.sum()), n_supported=int(support.sum()),
                                     support_fraction=float(support.sum()/m.sum()),
                                     rms_all_mm=float(np.sqrt(np.mean(err[m]**2))),
                                     rms_supported_mm=float(np.sqrt(np.mean(err[support]**2)))
                                     if support.any() else np.nan,
                                     orientation_ok=p["orientation_ok"], flip180=p["flip180"]))
        subset = pd.DataFrame([r for r in rows if r["pattern"] == str(pattern)])
        if subset.empty or subset[subset.model == "raw"].key.nunique() < MIN_GROUP_FRAMES:
            status["status"] = "insufficient_supported_folds"
        else:
            status["status"] = "heldout_executed"
            status["n_heldout_frames"] = subset[subset.model == "raw"].key.nunique()
            status["support_fraction_median"] = subset[subset.model == "raw"].support_fraction.median()
            pivot = subset.pivot(index="key", columns="model", values="rms_all_mm")
            status["rms_frame_mean_mm"] = pivot.mean().to_dict()
            status["rms_frame_median_mm"] = pivot.median().to_dict()
            status["paired_vs_raw"] = {name: paired_stats(pivot[name], pivot.raw)
                                       for name in ("board", "sensor", "both")}
            status["board_minus_sensor"] = paired_stats(pivot.board, pivot.sensor)
        summaries.append(status)
    return summaries, rows, fitrows, supportrows


def trend(v, x):
    v, x = np.asarray(v, float), np.asarray(x, float)
    m = np.isfinite(v) & np.isfinite(x)
    if m.sum() < 8 or np.ptp(x[m]) == 0:
        return dict(n=int(m.sum()))
    r, p = spearmanr(x[m], v[m])
    slope = np.polyfit(x[m], v[m], 1)[0]
    return dict(n=int(m.sum()), spearman_r=r, p_descriptive=p, ols_slope=slope)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RUNS_ROOT / 'calibration/20261009_sl_native_residual_all_history')
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    synthetic = sampling_synthetic_anchors()
    write_json(out / "sampling_synthetic_anchors.json", synthetic)
    write_json(out / "protocol.json", dict(date="2026-10-09", min_unique_group_frames=MIN_GROUP_FRAMES,
        min_training_frame_support_per_4x4_cell=MIN_SUPPORT_FRAMES,
        fields="board and sensor each 3 quadratic terms, both 6; fixed relative ridge 1e-3",
        fold="5 folds by native observation clusters; all corners of a frame stay together",
        plane="OLS SVD; normal +cache Z; constant/tilt quotient removed in templates, no absolute Z claim",
        sampling="E06 S0 strict bilinear, S1 nearest-valid-3x3; S2 corrected sqrt(W) least squares affine-11x11; legacy S2 retained separately; compare on common masks",
        S2_correction="E06 had A.T W A versus A.T W^2 B; E29 uses consistent A.T W B, with translation-equivariance anchors",
        material="1031 paper, 1222 hard board per user; all others unknown unless separately documented",
        scale="No nominal pitch used to adjust XYZ or fit residuals"))
    groups, frames, dup_manifest = collect()
    print(f"inputs: {len(groups)} groups, {len(frames)} eligible records", flush=True)
    write_json(out / "input_manifest.json", [dict(group_id=f["group"], key=f["key"], npz=f["npz"],
        gray=f["gray"], obs_id=f["obs_id"], fingerprint=f["fingerprint"], pattern_rc=f["pattern"],
        xyz_paths=f["xyz_paths"], detector=f["detector"], measurement_status=f["measurement_status"])
        for f in frames])
    duplicate_groups = defaultdict(list)
    for f in frames:
        duplicate_groups[f["obs_id"]].append(dict(group_id=f["group"], key=f["key"],
                                                  fingerprint=f["fingerprint"], npz=f["npz"]))
    write_json(out / "duplicate_observation_clusters.json", [dict(obs_id=obs, members=members)
               for obs, members in duplicate_groups.items() if len(members) > 1])
    sampling = resample(frames, out)
    write_json(out / "sampling_observations.json", sampling)
    per_frame, delta_rows, points, legacy_rows = [], [], [], []
    by_group = defaultdict(list)
    anchors = []
    for f in frames:
        by_group[f["group"]].append(f)
        f["metrics"] = {}
        for strategy, xyz in f["samples"].items():
            met, plane_data = metrics(xyz, f["rc"], f["pattern"])
            f["metrics"][strategy] = met
            per_frame.append(dict(group_id=f["group"], key=f["key"], obs_id=f["obs_id"],
                fingerprint=f["fingerprint"], pattern=str(f["pattern"]), strategy=strategy,
                sampling_status=f.get("sampling_status"),
                local_invalid_fraction_median=np.nanmedian(f["invalid"]),
                local_zspan_median_mm=np.nanmedian(f["zspan"]), **met))
            if strategy == "S0":
                anchors.append(abs(met["plane_rms_mm"] - np.sqrt(np.nanmean(f["saved_plane_residual"]**2))))
                residual = plane_data[2]
                for i in range(len(xyz)):
                    points.append(dict(group_id=f["group"], key=f["key"], obs_id=f["obs_id"],
                        r=int(f["rc"][i, 0]), c=int(f["rc"][i, 1]), x=f["xy"][i, 0], y=f["xy"][i, 1],
                        z=xyz[i, 2], residual_mm=residual[i],
                        local_invalid=f["invalid"][i], local_zspan_mm=f["zspan"][i]))
        for strategy in ("S1", "S2", "S2_legacy"):
            if strategy not in f["samples"]:
                continue
            common = np.isfinite(f["samples"]["S0"]).all(1) & np.isfinite(f["samples"][strategy]).all(1)
            m0, _ = metrics(f["samples"]["S0"], f["rc"], f["pattern"], common)
            ms, _ = metrics(f["samples"][strategy], f["rc"], f["pattern"], common)
            delta_rows.append(dict(group_id=f["group"], key=f["key"], obs_id=f["obs_id"],
                strategy=strategy, n_S0=f["metrics"]["S0"]["n_points"], n_strategy=f["metrics"][strategy]["n_points"],
                n_common=int(common.sum()), sampling_status=f.get("sampling_status"),
                **{f"delta_{k}": ms[k]-m0[k] for k in ("pitch_mm", "pitch_h_mm", "pitch_v_mm",
                    "row_span_mm", "col_span_mm", "row_per_interval_mm", "col_per_interval_mm", "plane_rms_mm", "depth_mm")}))
        if "S2" in f["samples"] and "S2_legacy" in f["samples"]:
            old, new = f["samples"]["S2_legacy"], f["samples"]["S2"]
            common = np.isfinite(old).all(1) & np.isfinite(new).all(1)
            mo, _ = metrics(old, f["rc"], f["pattern"], common)
            mn, _ = metrics(new, f["rc"], f["pattern"], common)
            dz = new[common, 2]-old[common, 2]
            legacy_rows.append(dict(group_id=f["group"], key=f["key"], obs_id=f["obs_id"],
                n_old=int(np.isfinite(old).all(1).sum()), n_new=int(np.isfinite(new).all(1).sum()), n_common=int(common.sum()),
                dz_mean=float(np.mean(dz)) if len(dz) else np.nan,
                abs_dz_median=float(np.median(np.abs(dz))) if len(dz) else np.nan,
                abs_dz_max=float(np.max(np.abs(dz))) if len(dz) else np.nan,
                **{f"delta_{k}": mn[k]-mo[k] for k in ("pitch_mm", "row_span_mm", "col_span_mm", "plane_rms_mm")}))
    pd.DataFrame(per_frame).to_csv(out / "geometry_per_frame.csv", index=False)
    pd.DataFrame(delta_rows).to_csv(out / "sampling_delta_per_frame.csv", index=False)
    pd.DataFrame(points).to_csv(out / "s0_corner_residuals.csv", index=False)
    pd.DataFrame(legacy_rows).to_csv(out / "S2_corrected_minus_legacy_per_frame.csv", index=False)
    group_results, cv_rows, fitrows, supports = [], [], [], []
    global_obs_set_seen = {}
    for group in sorted(groups):
        fs = by_group[group]
        g = groups[group]
        unique = {}
        for f in sorted(fs, key=lambda a: a["key"]):
            unique.setdefault(f["obs_id"], f)
        fs_unique = list(unique.values())
        observed_set = tuple(sorted(unique))
        same_as = global_obs_set_seen.get(observed_set) if observed_set else None
        if observed_set and same_as is None:
            global_obs_set_seen[observed_set] = group
        row = dict(g, unique_native_observations=len(unique),
                   exact_observation_set_copy_of=same_as,
                   patterns=dict(Counter(str(f["pattern"]) for f in fs)),
                   material="paper" if group.startswith("20251031/") else
                            "hard_board" if group.startswith("20251222/") else "unknown")
        if fs_unique:
            row["geometry_S0"] = {key: q([f["metrics"]["S0"][key] for f in fs_unique])
                                  for key in ("pitch_mm", "pitch_h_mm", "pitch_v_mm", "hv_ratio", "row_span_mm",
                                              "col_span_mm", "plane_rms_mm", "depth_mm", "tilt_deg")}
            row["sampling"] = {}
            for strategy in ("S1", "S2", "S2_legacy"):
                records = [r for r in delta_rows if r["group_id"] == group and r["strategy"] == strategy]
                dedup = {r["obs_id"]: r for r in records}
                vals = list(dedup.values())
                row["sampling"][strategy] = {key: q([r[key] for r in vals]) for key in
                    ("delta_pitch_mm", "delta_row_span_mm", "delta_col_span_mm", "delta_row_per_interval_mm",
                     "delta_col_per_interval_mm", "delta_plane_rms_mm", "delta_depth_mm")}
                row["sampling"][strategy]["coverage_common_over_S0"] = (
                    sum(r["n_common"] for r in vals)/max(1, sum(r["n_S0"] for r in vals)))
            row["trends_by_pattern"] = {}
            for pattern in sorted({f["pattern"] for f in fs_unique}):
                pf = [f for f in fs_unique if f["pattern"] == pattern]
                row["trends_by_pattern"][str(pattern)] = {
                    f"{y}_vs_{x}": trend([f["metrics"]["S0"][y] for f in pf],
                                         [f["metrics"]["S0"][x] for f in pf])
                    for y in ("hv_ratio", "plane_rms_mm", "pitch_mm") for x in ("depth_mm", "tilt_deg")}
        cv, cr, fr, sr = cv_group(group, fs)
        row["template_cv_strata"] = cv
        group_results.append(row)
        cv_rows.extend(cr); fitrows.extend(fr); supports.extend(sr)
        print(f"templates {group}: {len(fs)} records/{len(unique)} unique, "
              f"{sum(s['status']=='heldout_executed' for s in cv)} strata executed", flush=True)
    pd.DataFrame(cv_rows).to_csv(out / "templates_cv_per_frame.csv", index=False)
    pd.DataFrame(fitrows).to_csv(out / "templates_train_fits.csv", index=False)
    pd.DataFrame(supports).to_csv(out / "templates_train_support.csv", index=False)
    write_json(out / "group_results.json", group_results)
    trends_rows = [dict(group_id=g["group_id"], pattern=pattern, comparison=name, **values)
                   for g in group_results for pattern, comparisons in g.get("trends_by_pattern", {}).items()
                   for name, values in comparisons.items()]
    pd.DataFrame(trends_rows).to_csv(out / "geometry_trends_by_pattern.csv", index=False)
    flat = []
    for r in group_results:
        a = {k:r[k] for k in ("group_id", "dataset", "attempted", "eligible", "unique_native_observations",
                               "exact_observation_set_copy_of", "material")}
        a["status_counts"] = json.dumps(r["status_counts"])
        a["patterns"] = json.dumps(r["patterns"])
        for k, v in r.get("geometry_S0", {}).items():
            a[f"{k}_median"] = v.get("median")
        a["template_strata_executed"] = sum(s["status"] == "heldout_executed" for s in r["template_cv_strata"])
        for k, v in r.get("sampling", {}).items():
            a[f"{k}_pitch_delta_median_mm"] = v["delta_pitch_mm"].get("median")
            a[f"{k}_plane_delta_median_mm"] = v["delta_plane_rms_mm"].get("median")
            a[f"{k}_common_coverage"] = v["coverage_common_over_S0"]
        flat.append(a)
    pd.DataFrame(flat).to_csv(out / "group_coverage_geometry.csv", index=False)
    cv_table = []
    for r in group_results:
        for s in r["template_cv_strata"]:
            t = {k: s.get(k) for k in ("group_id", "pattern_rc", "n_records", "n_unique_frames", "status", "n_heldout_frames", "support_fraction_median")}
            t["copy_of"] = r["exact_observation_set_copy_of"]
            if s["status"] == "heldout_executed":
                for key, val in s["rms_frame_mean_mm"].items():
                    t[f"{key}_frame_mean_rms_mm"] = val
                for key, val in s["paired_vs_raw"].items():
                    for stat in ("mean_delta", "wins", "wilcoxon_p"):
                        t[f"{key}_vs_raw_{stat}"] = val[stat]
                t["board_minus_sensor_mean"] = s["board_minus_sensor"]["mean_delta"]
                t["board_minus_sensor_p"] = s["board_minus_sensor"]["wilcoxon_p"]
            cv_table.append(t)
    cvdf = pd.DataFrame(cv_table)
    # A mixed source group can contain a template stratum copied from another
    # group even when its complete source group is not an exact copy.
    raw_cv = pd.DataFrame(cv_rows)
    raw_cv = raw_cv[raw_cv.model == "raw"]
    stratum_seen, stratum_aliases = {}, []
    cvdf["stratum_copy_of"] = None
    for index, row in cvdf.iterrows():
        if row["status"] != "heldout_executed":
            continue
        pattern = str(tuple(row["pattern_rc"]))
        keys = tuple(sorted(raw_cv[(raw_cv.group_id == row["group_id"]) &
                                   (raw_cv.pattern == pattern)].obs_id.unique()))
        signature = (pattern, keys)
        current = f"{row['group_id']}|{pattern}"
        if signature in stratum_seen:
            cvdf.loc[index, "stratum_copy_of"] = stratum_seen[signature]
            stratum_aliases.append(dict(stratum=current, copy_of=stratum_seen[signature], n_frames=len(keys)))
        else:
            stratum_seen[signature] = current
    write_json(out / "template_cv_equivalent_sets.json", stratum_aliases)
    cvdf.to_csv(out / "template_cv_summary.csv", index=False)
    summary = dict(source_summary_count=len(list(SLROOT.glob("*/sl_native/summary.json"))),
        source_set_groups=len(groups), attempted_records=sum(g["attempted"] for g in groups.values()), eligible_records=len(frames),
        unique_native_observation_clusters=len({f["obs_id"] for f in frames}),
        unique_corner_observation_fingerprints=len({f["fingerprint"] for f in frames}),
        groups_with_measurements=sum(r["eligible"] > 0 for r in group_results),
        exact_observation_set_copy_groups=sum(bool(r["exact_observation_set_copy_of"]) for r in group_results),
        template_executed_strata=int((cvdf.status == "heldout_executed").sum()),
        template_distinct_observation_sets=len(stratum_seen),
        template_exact_copy_strata=len(stratum_aliases),
        template_unique_native_observation_clusters=int(raw_cv.obs_id.nunique()),
        template_executed_groups=sum(any(s["status"] == "heldout_executed" for s in r["template_cv_strata"]) for r in group_results),
        sampling_corner_observations=len(sampling),
        sampling_record_count=sum(f.get("sampling_status") in ("resampled", "S0_source_drift") for f in frames),
        sampling_status_counts=dict(Counter(f.get("sampling_status") for f in frames)),
        s0_recompute_max_abs_diff_mm=max((r["s0_anchor"] for r in sampling if np.isfinite(r["s0_anchor"])), default=np.nan),
        s0_recompute_support_mismatch=sum(r["s0_support_mismatch"] for r in sampling),
        ols_plane_saved_rms_max_abs_diff_mm=np.nanmax(anchors),
        S2_synthetic_anchors=synthetic,
        duplicate_evidence=str(DUPS),
        boundaries=["The 1096 candidate records are not 1096 independent captures.",
          "Board coordinates have geometric 180-degree canonicalization, not coded physical corner identities.",
          "Residual template comparison does not separate surface shape, reflectance and SL optical/mechanical effects.",
          "Planes remove absolute offset/tilt; no absolute Z or axial scale bound follows.",
          "P-values are frame-level paired conditional diagnostics across many groups, not family-wide discovery thresholds."])
    inv = json.loads((ROOT / "docs/calibration/experiments/20260930_qualification_inventory/qualification_inventory.json").read_text(encoding="utf-8"))
    sl_only_ids = {it["id"] for it in inv["items"] if it["kind"] == "sl_only_group"}
    summary["E22_sl_only_qualification_groups"] = len(sl_only_ids)
    summary["E22_sl_only_groups_with_records"] = sum(r["eligible"] > 0 for r in group_results if r["group_id"] in sl_only_ids)
    summary["E22_sl_only_eligible_records"] = sum(r["eligible"] for r in group_results if r["group_id"] in sl_only_ids)
    geo = pd.DataFrame(per_frame)
    global_s0 = geo[geo.strategy == "S0"].drop_duplicates("obs_id")
    summary["global_native_unique_S0_geometry"] = {key: q(global_s0[key]) for key in
        ("plane_rms_mm", "hv_ratio", "depth_mm", "tilt_deg")}
    ld = pd.DataFrame(legacy_rows).drop_duplicates("obs_id")
    summary["S2_corrected_minus_legacy_unique_observations"] = {key: q(ld[key]) for key in
        ("dz_mean", "abs_dz_median", "abs_dz_max", "delta_pitch_mm", "delta_row_span_mm", "delta_col_span_mm", "delta_plane_rms_mm")}
    summary["S2_legacy_valid_points_unique_observations"] = int(ld.n_old.sum())
    summary["S2_corrected_valid_points_unique_observations"] = int(ld.n_new.sum())
    write_json(out / "summary.json", summary)
    make_figures(group_results, cvdf, out)
    print(json.dumps(clean(summary), ensure_ascii=False, indent=2), flush=True)


def make_figures(groups, cvdf, out):
    active = [g for g in groups if g["eligible"] and not g["exact_observation_set_copy_of"]]
    fig, ax = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    hv = [g["geometry_S0"]["hv_ratio"]["median"] for g in active]
    rms = [g["geometry_S0"]["plane_rms_mm"]["median"] for g in active]
    depth = [g["geometry_S0"]["depth_mm"]["median"] for g in active]
    ax[0, 0].scatter(depth, hv, s=30)
    ax[0, 0].axhline(1, color="k", ls="--", lw=1)
    ax[0, 0].set(xlabel="Group median depth (mm)", ylabel="Horizontal / vertical pitch")
    ax[0, 1].scatter(depth, rms, s=30)
    ax[0, 1].set(xlabel="Group median depth (mm)", ylabel="Group median plane RMS (mm)", yscale="log")
    for strategy in ("S1", "S2"):
        ds = [g["sampling"][strategy]["delta_pitch_mm"].get("median", np.nan) for g in active]
        dr = [g["sampling"][strategy]["delta_plane_rms_mm"].get("median", np.nan) for g in active]
        ax[1, 0].scatter(ds, dr, label=strategy)
    ax[1, 0].set(xlabel="Median common-mask pitch delta (mm)", ylabel="Median plane RMS delta (mm)")
    ax[1, 0].legend()
    used = cvdf[(cvdf.status == "heldout_executed") & cvdf.stratum_copy_of.isna()]
    for name in ("board", "sensor", "both"):
        ax[1, 1].scatter(used.raw_frame_mean_rms_mm, used[f"{name}_frame_mean_rms_mm"], label=name)
    lim = max(used.raw_frame_mean_rms_mm.max(), used.board_frame_mean_rms_mm.max())*1.1
    ax[1, 1].plot([0, lim], [0, lim], "k--", lw=1)
    ax[1, 1].set(xlabel="Raw held-out frame mean RMS (mm)", ylabel="Template residual RMS (mm)")
    ax[1, 1].legend()
    fig.savefig(out / "all_history_sl_panels.png", dpi=150)
    ax[0, 0].set_ylim(.99, 1.01)
    ax[1, 0].set_xlim(-.04, .04)
    ax[1, 0].set_ylim(-.3, .3)
    ax[1, 1].set_xlim(0, .7)
    ax[1, 1].set_ylim(0, .7)
    fig.suptitle("Zoom of central ranges; full ranges and outliers retained in all_history_sl_panels.png")
    fig.savefig(out / "all_history_sl_zoom.png", dpi=150)
    plt.close(fig)
    anchors = [("20251031/checkerboard", "paper / 1031"), ("20251222/checkerboard", "hard / 1222"),
               ("20260526_2/checker_remap", "0526_2 / material unknown")]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    for aa, (gid, title) in zip(ax, anchors):
        s = used[used.group_id == gid]
        if len(s):
            r = s.iloc[0]
            aa.bar(["raw", "board", "sensor", "both"], [r[f"{v}_frame_mean_rms_mm"] for v in ("raw", "board", "sensor", "both")])
        aa.set(title=title, ylabel="Held-out frame mean plane residual RMS (mm)")
    fig.savefig(out / "known_material_template_controls.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
