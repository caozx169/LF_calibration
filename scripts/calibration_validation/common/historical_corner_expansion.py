"""E25: historical LF/SL expansion with one frozen, explicitly new LK observer.

All raw assets are read-only. Center corner IDs come from the already audited
camera observation export; they are NEVER reassigned between frames. Optical
flow uses images only, and all K/D/T/A/C/field fitting uses the evaluation fold's
training subset. The observer is not the production 37-view corner detector.
"""
from __future__ import annotations

from configs.contracts import resolve_runtime_path

from configs.contracts import RUNS_ROOT

import argparse
import hashlib
import json
import math
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import scipy.optimize
import scipy.spatial
import scipy.stats
import tifffile

import scripts.calibration_validation.common.corner_2x2_half_table as C

ROOT = Path(__file__).resolve().parents[3]
BASE = RUNS_ROOT / 'calibration/20260930_all_sl'
DEFAULT_OUT = RUNS_ROOT / 'calibration/20261009_historical_corner_expansion'
OFFSETS = np.array([(v - 4, u - 4) for v in range(9) for u in range(9)
                    if (v == 4 or u == 4) and max(abs(v - 4), abs(u - 4)) <= 3])
PAGES = ((OFFSETS[:, 0] + 4) * 9 + OFFSETS[:, 1] + 4).astype(int)
CENTER = int(np.flatnonzero((OFFSETS == 0).all(1))[0])
PROTOCOL = dict(observer="seeded_forward_backward_LK_cross13_v2",
                seed="audited frame's camera observation corner XY, minus one",
                normalization="per-page finite p0.5..p99.5 linear uint8 clipping",
                window=[21, 21], max_level=2, max_iter=30, epsilon=0.01,
                min_eig_threshold=1e-5, fb_max_px=0.5, displacement_max_px=48.0,
                corner_min_noncenter_fraction=0.75, field_grid=[4, 3],
                field_min_corner_samples=10, field_iterations=2,
                field_stability_min_frames_per_half_cell=2,
                fit_loss="soft_l1", fit_fscale=0.3,
                views_offsets_vu=OFFSETS.tolist(), pages_zero_based=PAGES.tolist(),
                curve="D=p*(1000/Z)+c; candidate +q*(1000/Z)^2",
                prediction_gate="finite, real inverse and positive depth only",
                raw81_vs_exported_source_center_correlation_min=0.95,
                pixel_convention="MATLAB center XY retained for references and field blocks",
                all_source_pages_must_equal=81)
EXCLUDED_SCALE = {"20241025", "20241126", "20250414", "legacy_tmp"}
REFERENCE_SCHEME = "interleaved5"


def json_write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                                    default=lambda x: x.item() if hasattr(x, "item") else str(x)),
                          encoding="utf-8")


def finite_float(x):
    return float(x) if np.isfinite(x) else None


def resolve_source(path):
    return Path(path) if path else None


def inspect_tiff(path):
    if path is None or not path.is_file():
        return dict(exists=False)
    try:
        with tifffile.TiffFile(path) as tf:
            p = tf.pages[0]
            return dict(exists=True, pages=len(tf.pages), shape=list(p.shape),
                        dtype=str(p.dtype), size_bytes=path.stat().st_size,
                        mtime_ns=path.stat().st_mtime_ns)
    except Exception as e:
        return dict(exists=True, error=f"{type(e).__name__}: {e}")


def inventory(datasets, out):
    rows = []
    for d in datasets:
        ds = d["dataset"]
        models_path = BASE / ds / "extrinsic_verified/models.json"
        models = json.loads(models_path.read_text(encoding="utf-8")) if models_path.is_file() else []
        entries = [e for e in models if (e["kd_mode"], e["scheme"]) ==
                   ("train_radial2", "interleaved5")]
        kd_status = "train_radial2" if len(entries) == 5 else "no_train_only_KD_folds"
        default_set = Path(d.get("stage", {}).get("depthCacheRoot") or "checkerboard").name
        for p in d["poses"]:
            source = resolve_source(p.get("sourceFile"))
            raw = resolve_source(p.get("raw81SourceFile"))
            si, ri = inspect_tiff(source), inspect_tiff(raw)
            # Never infer chosen-view page semantics. Use an actually present 81-page stack.
            selected = source if si.get("pages") == 81 else raw if ri.get("pages") == 81 else None
            selected_info = si if selected == source else ri if selected else {}
            key = p.get("slKey", default_set + "/" + source.stem)
            reason = "eligible_stack_and_trainfold_reference" if selected and len(entries) == 5 else (
                "no_81_page_stack" if selected is None else "stored_KD_only_diagnostic")
            xy = np.asarray(p["imagePointsMatlabXY"], float)
            det = np.asarray(p.get("detectedKeypoints", np.isfinite(xy).all(1)), bool)
            rows.append(dict(dataset=ds, key=key, source_file=str(source),
                             raw_source_file=str(raw) if raw else None,
                             selected_file=str(selected) if selected else None,
                             source_info=si, raw_info=ri, selected_info=selected_info,
                             kd_status=kd_status, status=reason,
                             excluded_nominal_scale_diagnostic=ds in EXCLUDED_SCALE,
                             n_world_corners=len(xy), n_seed_valid=int((det & np.isfinite(xy).all(1)).sum()),
                             source_mapping_status=p.get("sourceMappingStatus"),
                             source_center_page_1based=p.get("centerPage1Based", d.get("stage", {}).get("centerViewStackIndex")),
                             nominal_square_mm=d.get("nominalSquareSizeMm", d.get("stage", {}).get("squareSize")),
                             world_corner_indices=p.get("worldCornerIndices1Based"),
                             seed_xy=xy.tolist(), seed_valid=det.tolist()))
        print(f"inventory {ds}: {sum(r['dataset']==ds and r['selected_file'] is not None for r in rows)}/{len(d['poses'])} angular stacks; {kd_status}", flush=True)
    json_write(out / "inventory.json", rows)
    flat = [{k: v for k, v in r.items() if k not in ("seed_xy", "seed_valid", "world_corner_indices", "source_info", "raw_info", "selected_info")}
            | {f"selected_{k}": v for k, v in r["selected_info"].items()} for r in rows]
    pd.DataFrame(flat).to_csv(out / "inventory.csv", index=False)
    return rows


def gray_uint8(im):
    im = np.asarray(im)
    if im.ndim != 2:
        raise ValueError(f"expected grayscale page, got {im.shape}")
    good = np.isfinite(im)
    vals = im[good]
    lo, hi = np.percentile(vals, [0.5, 99.5])
    if hi <= lo:
        raise ValueError("flat or invalid page")
    norm = np.clip((np.where(good, im, lo).astype(np.float32) - lo) / (hi - lo), 0, 1)
    return np.rint(norm * 255).astype(np.uint8)


def tracking_cache_path(out, row):
    token = hashlib.sha256((row["key"] + "|" + str(row["selected_file"])).encode()).hexdigest()[:16]
    return out / "tracking" / row["dataset"] / (token + ".npz")


def track_one(row, out):
    cache = tracking_cache_path(out, row)
    signature = hashlib.sha256(json.dumps([PROTOCOL, row["selected_info"], row["seed_xy"],
                                         row["seed_valid"]], sort_keys=True).encode()).hexdigest()
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as z:
            if str(z["signature"]) == signature:
                return dict(dataset=row["dataset"], key=row["key"], cache=str(cache),
                            cached=True, **json.loads(str(z["diagnostics"])))
    cache.parent.mkdir(parents=True, exist_ok=True)
    xy = np.asarray(row["seed_xy"], float)
    seed_ok = np.asarray(row["seed_valid"], bool) & np.isfinite(xy).all(1)
    idx = np.flatnonzero(seed_ok)
    pts0 = (xy[idx] - 1).astype(np.float32).reshape(-1, 1, 2)
    nv, nc = len(PAGES), len(xy)
    tracked = np.full((nc, 2, nv), np.nan, np.float32)
    fb_error = np.full((nc, nv), np.nan, np.float32)
    success = np.zeros((nc, nv), bool)
    elapsed = time.time()
    with tifffile.TiffFile(row["selected_file"]) as tf:
        if len(tf.pages) != 81:
            raise ValueError("page count changed after inventory")
        center = gray_uint8(tf.pages[40].asarray())
        h, w = center.shape
        source_center_corr = 1.0 if row["selected_file"] == row["source_file"] else None
        if row["selected_file"] != row["source_file"] and row.get("source_center_page_1based"):
            with tifffile.TiffFile(row["source_file"]) as sf:
                source_center = gray_uint8(sf.pages[int(row["source_center_page_1based"]) - 1].asarray())
            if source_center.shape == center.shape:
                source_center_corr = float(np.corrcoef(source_center[::8, ::8].ravel(), center[::8, ::8].ravel())[0, 1])
            else:
                raise ValueError("raw81 selected stack and audited source center have different image dimensions")
            if source_center_corr < 0.95:
                raise ValueError(f"raw81 vs audited source center image correlation {source_center_corr:.5f} < fixed 0.95 identity gate")
        tracked[idx, :, CENTER] = xy[idx]
        fb_error[idx, CENTER] = 0
        success[idx, CENTER] = True
        lk = dict(winSize=(21, 21), maxLevel=2,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
                  minEigThreshold=1e-5)
        for vi, page in enumerate(PAGES):
            if vi == CENTER:
                continue
            image = gray_uint8(tf.pages[int(page)].asarray())
            if image.shape != center.shape:
                raise ValueError("page dimensions change inside stack")
            dest, st, _ = cv2.calcOpticalFlowPyrLK(center, image, pts0, None, **lk)
            back, stb, _ = cv2.calcOpticalFlowPyrLK(image, center, dest, None, **lk)
            err = np.linalg.norm((back - pts0).reshape(-1, 2), axis=1)
            delta = np.linalg.norm((dest - pts0).reshape(-1, 2), axis=1)
            dp = dest.reshape(-1, 2)
            ok = (st.ravel() > 0) & (stb.ravel() > 0) & (err <= 0.5) & (delta <= 48)
            ok &= np.isfinite(dp).all(1) & (dp[:, 0] >= 0) & (dp[:, 0] < w) & (dp[:, 1] >= 0) & (dp[:, 1] < h)
            tracked[idx[ok], :, vi] = dp[ok] + 1
            fb_error[idx, vi] = err
            success[idx, vi] = ok
    non = np.arange(nv) != CENTER
    if len(idx) > 1:
        pitch = scipy.spatial.cKDTree(xy[idx]).query(xy[idx], k=2)[0][:, 1]
        flow = np.linalg.norm(tracked[idx, :, :] - xy[idx, :, None], axis=1)
        alias_possible = success[idx][:, non] & (flow[:, non] > 0.5 * pitch[:, None])
        alias_fraction = float(alias_possible.sum() / max(1, success[idx][:, non].sum()))
        pitch_med = float(np.median(pitch))
    else:
        alias_fraction, pitch_med = None, None
    diag = dict(n_seed=int(len(idx)), n_world=int(nc),
                raw_vs_audited_source_center_correlation=source_center_corr,
                track_fraction=float(success[:, non].sum() / max(1, len(idx) * non.sum())),
                fb_error_median_px=finite_float(np.nanmedian(fb_error[:, non])),
                fb_error_p95_px=finite_float(np.nanpercentile(fb_error[:, non], 95)),
                center_nearest_corner_spacing_median_px=pitch_med,
                accepted_flow_exceeds_half_local_corner_spacing_fraction=alias_fraction,
                shape_hw=[h, w], seconds=float(time.time() - elapsed))
    np.savez_compressed(cache, signature=signature, tracked=tracked, fb_error=fb_error,
                        success=success, diagnostics=json.dumps(diag), seed_valid=seed_ok,
                        pages=PAGES, offsets=OFFSETS)
    return dict(dataset=row["dataset"], key=row["key"], cache=str(cache), cached=False, **diag)


def disparity(pts):
    delta = pts - pts[:, :, CENTER, None]
    l2 = (OFFSETS ** 2).sum(1)
    d = np.full((len(pts), len(OFFSETS)), np.nan)
    non = l2 > 0
    d[:, non] = ((delta[:, 0, non] * OFFSETS[non, 1]) +
                (delta[:, 1, non] * OFFSETS[non, 0])) / l2[non]
    return d


def fit_curve(z, dv, quadratic=False):
    z = np.repeat(np.asarray(z, float), dv.shape[1])
    d = dv.ravel()
    ok = np.isfinite(z) & (z > 0) & np.isfinite(d)
    w, d = 1000 / z[ok], d[ok]
    if len(w) < 50:
        return dict(p=np.nan, q=np.nan, c=np.nan, n=int(len(w)), train_rms=np.nan)
    design = np.c_[w, np.ones(len(w))] if not quadratic else np.c_[w, w ** 2, np.ones(len(w))]
    x0 = np.linalg.lstsq(design, d, rcond=None)[0]
    fit = scipy.optimize.least_squares(lambda p: design @ p - d, x0, loss="soft_l1", f_scale=0.3)
    p, q, c = (fit.x[0], 0., fit.x[1]) if not quadratic else fit.x
    der = p + 2 * q * np.array([w.min(), w.max()])
    return dict(p=float(p), q=float(q), c=float(c), n=int(len(w)),
                train_rms=float(np.sqrt(np.mean((design @ fit.x - d) ** 2))),
                w_min=float(w.min()), w_max=float(w.max()),
                quadratic_monotone_train=bool(np.prod(der) > 0),
                inverse_branch_sign=float(np.sign(np.mean(der))))


def invert(d, fit):
    p, q, c = fit["p"], fit["q"], fit["c"]
    if abs(q) < 1e-12:
        w = (d - c) / p
    elif fit.get("quadratic_monotone_train", False):
        disc = p ** 2 + 4 * q * (d - c)
        with np.errstate(invalid="ignore"):
            # Choose the single branch having the training curve's derivative sign.
            w = (-p + fit["inverse_branch_sign"] * np.sqrt(disc)) / (2 * q)
    else:
        w = np.full_like(d, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = 1000 / w
    z[~np.isfinite(z) | (z <= 0)] = np.nan
    return z


def block_ids(xy, w, h):
    return np.c_[np.clip(((xy[:, 0] - 1) / w * 4).astype(int), 0, 3),
                 np.clip(((xy[:, 1] - 1) / h * 3).astype(int), 0, 2)]


def field_fit(d, z, blocks):
    off = np.zeros((4, 3, d.shape[1]))
    dc = d.copy()
    for _ in range(2):
        fit = fit_curve(z, dc)
        residual = dc - (fit["p"] * (1000 / z[:, None]) + fit["c"])
        for bx in range(4):
            for by in range(3):
                mask = (blocks[:, 0] == bx) & (blocks[:, 1] == by)
                r = residual[mask]
                if len(r) == 0:
                    continue
                cnt = np.isfinite(r).sum(0)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med = np.nanmedian(r, axis=0)
                delta = np.where(cnt >= 10, np.nan_to_num(med), 0)
                off[bx, by] += delta
                dc[mask] -= delta
    return off, fit_curve(z, dc)


def corr_safe(a, b, minimum=12):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < minimum or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan
    return np.corrcoef(a[ok], b[ok])[0, 1]


def stable_field(frames, resid_name, cols, n_split=100):
    rng = np.random.default_rng(20261009)
    meds, mean_disparity_meds = [], []
    for group in frames:
        resid = group[resid_name][:, cols]
        block = group["blocks"]
        med = np.full((4, 3, len(cols)), np.nan)
        mean_med = np.full((4, 3), np.nan)
        for bx in range(4):
            for by in range(3):
                rr = resid[(block[:, 0] == bx) & (block[:, 1] == by)]
                if len(rr):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        med[bx, by] = np.nanmedian(rr, axis=0)
                        # This is the spatial target for the actual mean-D observer.
                        mean_med[bx, by] = np.nanmedian(np.nanmean(rr, axis=1))
        meds.append(med)
        mean_disparity_meds.append(mean_med)
    # Frame medians get equal weight; minimum 2 distinct frames in each half-cell.
    m = np.asarray(meds)
    mm = np.asarray(mean_disparity_meds)
    rs, rs_spatial, rs_centered, spatial_ncells = [], [], [], []
    for _ in range(n_split):
        ix = rng.permutation(len(m))
        a, b = np.array_split(ix, 2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ma, mb = np.nanmedian(m[a], axis=0), np.nanmedian(m[b], axis=0)
        ma[np.isfinite(m[a]).sum(0) < 2] = np.nan
        mb[np.isfinite(m[b]).sum(0) < 2] = np.nan
        rs.append(corr_safe(ma.ravel(), mb.ravel()))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ap = np.nanmedian(ma, axis=(0, 1)); bp = np.nanmedian(mb, axis=(0, 1))
            msa, msb = np.nanmedian(mm[a], axis=0), np.nanmedian(mm[b], axis=0)
        rs_centered.append(corr_safe((ma-ap).ravel(), (mb-bp).ravel()))
        msa[np.isfinite(mm[a]).sum(0) < 2] = np.nan
        msb[np.isfinite(mm[b]).sum(0) < 2] = np.nan
        spatial_ncells.append(int((np.isfinite(msa) & np.isfinite(msb)).sum()))
        rs_spatial.append(corr_safe(msa.ravel(), msb.ravel(), minimum=4))
    r = np.asarray(rs)
    r = r[np.isfinite(r)]
    def dist(values):
        values = np.asarray(values)
        values = values[np.isfinite(values)]
        return dict(median_r=float(np.median(values)) if len(values) else None,
                    q05_r=float(np.percentile(values, 5)) if len(values) else None,
                    q95_r=float(np.percentile(values, 95)) if len(values) else None,
                    n_valid_splits=int(len(values)))
    return dict(median_r=finite_float(np.median(r)) if len(r) else None,
                q05_r=finite_float(np.percentile(r, 5)) if len(r) else None,
                q95_r=finite_float(np.percentile(r, 95)) if len(r) else None,
                n_valid_splits=int(len(r)), method="equal-frame cell median, >=2 frames/cell/half",
                after_per_view_global_profile_removed=dist(rs_centered),
                mean_disparity_spatial_field=dist(rs_spatial),
                mean_disparity_spatial_common_cells_median=float(np.median(spatial_ncells)))


def get_references(ds):
    C.DATASET = ds
    if REFERENCE_SCHEME == "interleaved5":
        return C.load_references(BASE / ds / "extrinsic_verified/models.json",
                                 BASE / "camera_observations.json", BASE / ds / "sl_native")
    # Same evaluate/orientation code as the production reference helper, with
    # explicitly selected archived train-only depth/position split models.
    _, board, source_frames = C.load_inputs(BASE / "camera_observations.json", BASE / ds / "sl_native", ds)
    by_key = {f["key"]: f for f in source_frames}
    models = json.loads((BASE / ds / "extrinsic_verified/models.json").read_text(encoding="utf-8"))
    entries = [e for e in models if (e["kd_mode"], e["scheme"]) == ("train_radial2", REFERENCE_SCHEME)]
    if not entries:
        raise ValueError(f"No train-radial2 models for scheme {REFERENCE_SCHEME}")
    refs, fold_of = {}, {}
    for e in entries:
        fold = int(e["fold"])
        K, D = np.asarray(e["K"], float), np.asarray(e["D"], float)
        R, t = np.asarray(e["pixel_R"], float), np.asarray(e["pixel_t_mm"], float)
        for key in e["test_keys"]:
            fold_of[key] = fold
        for key in e["train_keys"] + e["test_keys"]:
            f = by_key[key]
            o = C.orientations(f, R, t, K, D)
            frozen = dict(f, perms=[(o["label"], o["perm"])])
            _, det = C.evaluate(frozen, board, K, D, R, t, "pixel", fold)
            refs[(fold, key)] = dict(xy=det["lf_image_xy_matlab"].astype(float),
                                    valid_mask=np.asarray(det["valid_mask"], bool),
                                    pnp_z=det["pnp_xyz_lf_mm"][:, 2].astype(float),
                                    sl_z=det["sl_xyz_lf_mm"][:, 2].astype(float))
    maes = []
    for key, fold in fold_of.items():
        r = refs[(fold, key)]
        m = r["valid_mask"] & np.isfinite(r["pnp_z"]) & np.isfinite(r["sl_z"])
        maes.append(float(np.mean(np.abs(r["pnp_z"][m] - r["sl_z"][m]))))
    return refs, fold_of, float(np.mean(maes))


def frame_metrics(key, fold, state, tr, ev, z, pred, obs_ok, common, track):
    ref_ok = np.isfinite(z) & (z > 0) & obs_ok
    valid = ref_ok & np.isfinite(pred)
    cm = common & ref_ok
    err, cerr = pred[valid] - z[valid], pred[cm] - z[cm]
    return dict(key=key, fold=fold, state=state, train_ref=tr, eval_ref=ev,
                n_observer=int(obs_ok.sum()), n_reference=int(ref_ok.sum()), n_valid=int(valid.sum()),
                n_common=int(cm.sum()), invalid_inverse=int((ref_ok & ~np.isfinite(pred)).sum()),
                mae=finite_float(np.mean(np.abs(err))) if len(err) else None,
                bias=finite_float(np.mean(err)) if len(err) else None,
                p95_abs=finite_float(np.percentile(np.abs(err), 95)) if len(err) else None,
                max_abs=finite_float(np.max(np.abs(err))) if len(err) else None,
                common_mae=finite_float(np.mean(np.abs(cerr))) if len(cerr) else None,
                common_bias=finite_float(np.mean(cerr)) if len(cerr) else None,
                track_fraction=track)


def paired_summary(df, a, b, metric="common_mae"):
    piv = df.pivot(index="key", columns="state", values=metric)
    if a not in piv or b not in piv:
        return {}
    delta = (piv[a] - piv[b]).dropna().to_numpy()
    if len(delta) == 0:
        return dict(n=0)
    try:
        pv = float(scipy.stats.wilcoxon(delta).pvalue) if np.any(delta) else 1.
    except ValueError:
        pv = None
    return dict(n=int(len(delta)), mean_delta=float(delta.mean()), median_delta=float(np.median(delta)),
                wins=int((delta < 0).sum()), losses=int((delta > 0).sum()),
                wilcoxon_p=pv, worst_regression_mm=float(delta.max()),
                best_improvement_mm=float(delta.min()))


def evaluate_dataset(ds, rows, tracking, out):
    family_out = out / ds
    family_out.mkdir(parents=True, exist_ok=True)
    refs, fold_of, sanity = get_references(ds)
    valid_tracks = {(t["dataset"], t["key"]): t for t in tracking if "error" not in t}
    frames, skipped = [], []
    for row in rows:
        key = row["key"]
        if key not in fold_of:
            # Some historical exports use a different default set, resolve by exact
            # source stem only when there is a UNIQUE roster key, never by corner XY.
            candidate = [k for k in fold_of if Path(k).name == Path(row["source_file"]).stem]
            if len(candidate) == 1:
                key = candidate[0]
        track = valid_tracks.get((ds, row["key"]))
        if key not in fold_of or track is None:
            skipped.append(dict(key=key, reason="no_paired_reference_roster" if key not in fold_of else "tracking_missing"))
            continue
        with np.load(resolve_runtime_path(track["cache"])) as z:
            pts = z["tracked"].astype(float)
            seed_ok = z["seed_valid"].astype(bool)
        ref = refs[(fold_of[key], key)]
        if pts.shape[0] != len(ref["xy"]):
            skipped.append(dict(key=key, reason="world_corner_count_differs"))
            continue
        # Identity check, not a pairing operation.
        center = pts[:, :, CENTER]
        m = seed_ok & np.isfinite(ref["xy"]).all(1)
        center_diff = float(np.max(np.abs(center[m] - ref["xy"][m]))) if m.any() else np.nan
        if center_diff > 1e-3:
            skipped.append(dict(key=key, reason="seed_center_reference_identity_mismatch", max_abs_xy=center_diff))
            continue
        h, w = track["shape_hw"]
        frames.append(dict(key=key, fold=fold_of[key], D=disparity(pts), blocks=block_ids(np.nan_to_num(center), w, h),
                           track_fraction=track["track_fraction"], center_identity_max_px=center_diff))
    if len(frames) < 5:
        summary = dict(dataset=ds, status="insufficient_valid_frames", n_frames=len(frames), skipped=skipped)
        json_write(family_out / "summary.json", summary)
        return summary
    out_rows, fits, residual_info = [], {}, {}
    for radius in (2, 3):
        cols = np.flatnonzero((np.abs(OFFSETS).max(1) <= radius) & (np.abs(OFFSETS).sum(1) > 0))
        protocol_name = f"LK_cross{len(cols)+1}"
        for train_ref in ("pnp", "sl"):
            for fold in sorted(set(fold_of.values())):
                train = [f for f in frames if f["fold"] != fold]
                test = [f for f in frames if f["fold"] == fold]
                if not test:
                    continue
                d, zz, bb = [], [], []
                for f in train:
                    rr = refs[(fold, f["key"])]
                    z = rr[train_ref + "_z"].copy()
                    if train_ref == "sl":
                        z[~rr["valid_mask"]] = np.nan
                    dd = f["D"][:, cols]
                    obs_ok = np.isfinite(dd).sum(1) >= math.ceil(len(cols)*0.75)
                    z[~obs_ok] = np.nan
                    d.append(dd); zz.append(z); bb.append(f["blocks"])
                d, z, blocks = np.concatenate(d), np.concatenate(zz), np.concatenate(bb)
                base_fit = fit_curve(z, d)
                off, field_curve = field_fit(d, z, blocks)
                quadratic = fit_curve(z, d, quadratic=True)
                tag = f"{protocol_name}|{train_ref}|fold{fold}"
                fits[tag] = dict(raw=base_fit, field=field_curve, quadratic=quadratic,
                                 n_train_frames=len(train), n_test_frames=len(test),
                                 field_max_abs=float(np.max(np.abs(off))))
                for f in test:
                    dd = f["D"][:, cols]
                    obs_ok = np.isfinite(dd).sum(1) >= math.ceil(len(cols)*0.75)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        dm = np.nanmean(dd, axis=1)
                        corrected = dd - off[f["blocks"][:, 0], f["blocks"][:, 1]]
                        dmc = np.nanmean(corrected, axis=1)
                    predictions = dict(raw=invert(dm, base_fit), field=invert(dmc, field_curve),
                                       quadratic=invert(dm, quadratic))
                    shared = obs_ok & np.isfinite(predictions["raw"]) & np.isfinite(predictions["field"])
                    # Quadratic paired results use their own separate common mask.
                    shared_q = obs_ok & np.isfinite(predictions["raw"]) & np.isfinite(predictions["quadratic"])
                    rr = refs[(fold, f["key"])]
                    for eval_ref in ("pnp", "sl"):
                        ze = rr[eval_ref + "_z"].copy()
                        if eval_ref == "sl":
                            ze[~rr["valid_mask"]] = np.nan
                        for state, pred in predictions.items():
                            record = frame_metrics(f["key"], fold, state, train_ref, eval_ref, ze, pred,
                                                   obs_ok, shared if state != "quadratic" else shared_q,
                                                   f["track_fraction"])
                            # Store same raw-versus-quadratic mask for comparison.
                            qm = shared_q & np.isfinite(ze)
                            record["quad_common_mae"] = finite_float(np.mean(np.abs(pred[qm] - ze[qm]))) if qm.any() else None
                            record["n_quad_common"] = int(qm.sum())
                            record["protocol"] = protocol_name
                            out_rows.append(record)
                    zown = rr[train_ref + "_z"].copy()
                    if train_ref == "sl":
                        zown[~rr["valid_mask"]] = np.nan
                    zown[~obs_ok] = np.nan
                    resid = f["D"] - (base_fit["p"] * (1000/zown[:, None]) + base_fit["c"])
                    f[f"resid_{protocol_name}_{train_ref}"] = resid
            residual_info[f"{protocol_name}|{train_ref}"] = stable_field(frames, f"resid_{protocol_name}_{train_ref}", cols)
    df = pd.DataFrame(out_rows)
    df.to_csv(family_out / "per_frame.csv", index=False)
    json_write(family_out / "fits.json", fits)
    aggregates = []
    for (protocol, tr, ev), gg in df.groupby(["protocol", "train_ref", "eval_ref"]):
        agg = dict(protocol=protocol, train_ref=tr, eval_ref=ev)
        for state, st in gg.groupby("state"):
            agg[state] = dict(frame_equal_mae=float(st.mae.mean()),
                              common_frame_equal_mae=float(st.common_mae.mean()),
                              n_frames=int(st.mae.notna().sum()), n_valid=int(st.n_valid.sum()),
                              n_reference=int(st.n_reference.sum()), invalid_inverse=int(st.invalid_inverse.sum()),
                              p95_of_frame_mae=float(st.mae.quantile(.95)), max_frame_mae=float(st.mae.max()))
        agg["field_minus_raw"] = paired_summary(gg, "field", "raw")
        agg["quadratic_minus_raw"] = paired_summary(gg, "quadratic", "raw", "quad_common_mae")
        aggregates.append(agg)
    # Angular linearity diagnostics are reference-free and use all existing tracked frames.
    angular = []
    for f in frames:
        d = f["D"]
        for axis in (0, 1):
            sel = np.flatnonzero((OFFSETS[:, 1-axis] == 0) & (OFFSETS[:, axis] != 0))
            plus = sorted([v for v in sel if OFFSETS[v, axis] > 0], key=lambda v: OFFSETS[v, axis])
            minus = sorted([v for v in sel if OFFSETS[v, axis] < 0], key=lambda v: -OFFSETS[v, axis])
            pair = np.abs(d[:, plus] - d[:, minus])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mad = np.nanmedian(np.abs(d[:, sel] - np.nanmedian(d[:, sel], axis=1)[:, None]))
            angular.append(dict(key=f["key"], axis="v" if axis == 0 else "u",
                                opposite_normalized_slope_difference_median=finite_float(np.nanmedian(pair)),
                                within_axis_slope_MAD_px_per_step=finite_float(mad)))
    pd.DataFrame(angular).to_csv(family_out / "angular_linearity.csv", index=False)
    summary = dict(dataset=ds, status="computed", protocol=PROTOCOL,
                   reference_scheme=REFERENCE_SCHEME,
                   n_observation_poses=len(rows), n_reference_roster=len(fold_of), n_frames=len(frames),
                   skipped=skipped, reference_sanity_mae_mm=sanity,
                   center_identity_max_px=max(f["center_identity_max_px"] for f in frames),
                   excluded_nominal_scale_diagnostic=ds in EXCLUDED_SCALE,
                   tracking_mean_fraction=float(np.mean([f["track_fraction"] for f in frames])),
                   tracking_min_fraction=float(np.min([f["track_fraction"] for f in frames])),
                   static_field_stability=residual_info, aggregates=aggregates)
    json_write(family_out / "summary.json", summary)
    for ag in aggregates:
        if ag["protocol"] == "LK_cross13" and ag["train_ref"] == ag["eval_ref"]:
            print(f"{ds} {ag['train_ref']}: raw {ag['raw']['frame_equal_mae']:.3f} -> field {ag['field']['frame_equal_mae']:.3f}; {ag['field_minus_raw']}", flush=True)
    return summary


def combine(out):
    summaries = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("*/summary.json"))]
    records = []
    for ss in summaries:
        if ss.get("status") != "computed":
            continue
        for ag in ss["aggregates"]:
            st = ss["static_field_stability"][ag["protocol"] + "|" + ag["train_ref"]]
            records.append(dict(dataset=ss["dataset"], protocol=ag["protocol"], train_ref=ag["train_ref"], eval_ref=ag["eval_ref"],
                                reference_scheme=ss.get("reference_scheme", "interleaved5"),
                                n_frames=ss["n_frames"], n_roster=ss["n_reference_roster"],
                                nominal_scale_diagnostic=ss["excluded_nominal_scale_diagnostic"],
                                tracking_mean_fraction=ss["tracking_mean_fraction"],
                                reference_sanity_mae_mm=ss["reference_sanity_mae_mm"],
                                stability_r=st["median_r"], stability_q05=st["q05_r"],
                                **{f"{state}_{k}": v for state in ("raw", "field", "quadratic") for k, v in ag[state].items()},
                                **{f"field_{k}": v for k, v in ag["field_minus_raw"].items()},
                                **{f"quadratic_{k}": v for k, v in ag["quadratic_minus_raw"].items()}))
    table = pd.DataFrame(records)
    table.to_csv(out / "family_comparison.csv", index=False)
    json_write(out / "summary.json", dict(protocol=PROTOCOL, family_summaries=summaries))
    if len(table):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        main = table[(table.protocol == "LK_cross13") & (table.train_ref == "pnp") & (table.eval_ref == "pnp") & ~table.nominal_scale_diagnostic].copy()
        fig, ax = plt.subplots(1, 2, figsize=(14, 6))
        main = main.sort_values("raw_frame_equal_mae")
        x = np.arange(len(main))
        ax[0].plot(x, main.raw_frame_equal_mae, "o-", label="raw")
        ax[0].plot(x, main.field_frame_equal_mae, "o-", label="trainfold spatial field")
        qfull = ((main.quadratic_n_valid == main.raw_n_valid) &
                 (main.quadratic_n_frames == main.raw_n_frames))
        ax[0].plot(x, main.quadratic_frame_equal_mae.where(qfull), "s--",
                   label="quadratic (same valid-count coverage)")
        ax[0].set_xticks(x, main.dataset, rotation=80)
        ax[0].set_yscale("log")
        ax[0].set_ylabel("Frame-equal held-out MAE (mm, log scale)")
        ax[0].legend(); ax[0].grid(alpha=.25)
        fractional_gain = -main.field_mean_delta / main.raw_common_frame_equal_mae
        ax[1].scatter(main.stability_r, fractional_gain)
        for _, r in main.iterrows():
            ax[1].annotate(r.dataset, (r.stability_r, -r.field_mean_delta/r.raw_common_frame_equal_mae), fontsize=7)
        ax[1].axhline(0, color="gray", lw=1)
        ax[1].set_xlabel("Equal-frame split-half field median r")
        ax[1].set_ylabel("Paired field improvement / raw common-mask MAE")
        ax[1].grid(alpha=.25)
        fig.suptitle("E25: new fixed LK cross13 observer; references are not absolute ground truth")
        fig.tight_layout(); fig.savefig(out / "historical_corner_expansion.png", dpi=180); plt.close(fig)
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--inventory-only", action="store_true")
    ap.add_argument("--combine-only", action="store_true")
    ap.add_argument("--reuse-inventory", action="store_true",
                    help="Use this run's already written complete per-frame TIFF inventory")
    args = ap.parse_args()
    os.chdir(ROOT)
    cv2.setNumThreads(1)
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    json_write(out / "protocol.json", PROTOCOL)
    if args.combine_only:
        combine(out); return
    datasets = json.loads((BASE / "camera_observations.json").read_text(encoding="utf-8"))["datasets"]
    inv = json.loads((out / "inventory.json").read_text(encoding="utf-8")) if args.reuse_inventory else inventory(datasets, out)
    if args.reuse_inventory:
        pose_of = {(d["dataset"], str(Path(p["sourceFile"]))):
                   p.get("centerPage1Based", d.get("stage", {}).get("centerViewStackIndex"))
                   for d in datasets for p in d["poses"]}
        for row in inv:
            row["source_center_page_1based"] = pose_of[(row["dataset"], row["source_file"])]
        json_write(out / "inventory.json", inv)
    if args.inventory_only:
        return
    candidates = [r for r in inv if r["selected_file"] and
                  (not args.datasets or r["dataset"] in args.datasets)]
    manifest_path = out / "tracking_manifest.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else []
    manifest = {(t["dataset"], t["key"]): t for t in previous}
    tracking = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        todo = {pool.submit(track_one, row, out): row for row in candidates}
        for i, future in enumerate(as_completed(todo), 1):
            row = todo[future]
            try:
                result = future.result()
            except Exception as e:
                result = dict(dataset=row["dataset"], key=row["key"], error=f"{type(e).__name__}: {e}")
            tracking.append(result)
            manifest[(result["dataset"], result["key"])] = result
            if i % 10 == 0 or "error" in result:
                print(f"tracking {i}/{len(todo)}: {row['dataset']}/{row['key']} {result.get('track_fraction', result.get('error'))}", flush=True)
            json_write(manifest_path, list(manifest.values()))
    for ds in sorted(set(r["dataset"] for r in candidates)):
        ds_rows = [r for r in inv if r["dataset"] == ds]
        if ds_rows[0]["kd_status"] != "train_radial2":
            family_out = out / ds; family_out.mkdir(parents=True, exist_ok=True)
            json_write(family_out / "summary.json", dict(dataset=ds,
                       status="tracking_only_no_trainfold_KD", n_observation_poses=len(ds_rows),
                       tracking=[t for t in tracking if t["dataset"] == ds],
                       reason="Stored K/D only: tracking QC available, formal train-only reference depth evaluation unavailable"))
            continue
        try:
            evaluate_dataset(ds, ds_rows, tracking, out)
        except Exception as e:
            import traceback
            traceback.print_exc()
            family_out = out / ds; family_out.mkdir(parents=True, exist_ok=True)
            json_write(family_out / "summary.json", dict(dataset=ds, status="evaluation_failed", error=f"{type(e).__name__}: {e}"))
    combine(out)
    print("all selected datasets complete", flush=True)


if __name__ == "__main__":
    main()
