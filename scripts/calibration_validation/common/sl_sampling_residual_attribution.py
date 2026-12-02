# -*- coding: utf-8 -*-
"""Package B: SL corner sampling sensitivity and board-vs-sensor residual attribution.

Fixed 2D corners come from the 2026-09-30 experiment NPZs (unchanged); only the XYZ
sampling strategy varies: S0 strict bilinear (current), S1 nearest-valid-3x3,
S2 robust local affine patch. Per-frame robust plane fits give signed normal
residuals; board orientation is canonicalized across frames (180-deg ambiguity
resolved against a reference frame). Repeatability of residual structure is tested
in board coordinates and in SL sensor coordinates with split-half correlations
against permutation nulls. Reads source caches only; writes only to --out.

Historical reproduction note (2026-10-09, E29): this file deliberately retains
the original S2 IRLS implementation, whose RHS weights were squared. S0/S1 and
the archived E07 outputs remain reproducible. New S2 assessments must use
sl_native_residual_all_history.py, which preserves S2_legacy alongside the
correct weighted least-squares result. Do not interpret legacy S2 failures as
physical depth discontinuities.

Retired (errata ER-05): the `S2_affine11` values and its failure label
"mixed_depth_window_rms_gt_1mm" are kept unchanged only so the archived E07
summary reproduces byte for byte. They are not a valid S2 measurement and the
label does not mean a mixed-depth window: in 0526_2 all 475 extra failures come
from the double weighting and disappear in the corrected solve (E29).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from configs.contracts import resolve_runtime_path

PRIMARY_SETS = {"20251222": "checkerboard", "20251031": "checkerboard", "20260526_2": "checker_remap"}
AFFINE_MIN_VALID = 12
AFFINE_RMS_FAIL_MM = 1.0
MIN_VALID_FOR_PLANE = 40
SENSOR_CELLS = 6
N_SPLITS = 200
N_PERMS = 200
RNG_SEED = 20260930


def load_xyz(prefix):
    xyz = np.stack([tifffile.imread(f"{prefix}_{c}.tif") for c in "xyz"], axis=-1).astype(np.float64)
    valid = np.isfinite(xyz).all(-1) & (xyz[..., 2] > 0)
    native_zero = (xyz[..., 0] == 0) & (xyz[..., 1] == 0) & (xyz[..., 2] == 1500)
    valid &= ~native_zero & ~(xyz == 0).all(-1)
    return xyz, valid


def sample_strategies(xyz, valid, xy):
    """Return dict of (n,3) sampled arrays plus per-corner failure labels for S1/S2."""
    h, w = xyz.shape[:2]
    n = len(xy)
    out = {"S0_bilinear": np.full((n, 3), np.nan),
           "S1_nearest3x3": np.full((n, 3), np.nan),
           "S2_affine11": np.full((n, 3), np.nan)}
    fail = {"S1_nearest3x3": np.array(["ok"] * n, dtype=object),
            "S2_affine11": np.array(["ok"] * n, dtype=object)}
    gray_win_stats = np.full(n, np.nan)
    for i, (x, y) in enumerate(xy):
        if not np.isfinite([x, y]).all():
            fail["S1_nearest3x3"][i] = "corner_xy_nonfinite"
            fail["S2_affine11"][i] = "corner_xy_nonfinite"
            continue
        xi, yi = int(np.floor(x)), int(np.floor(y))
        if not (0 <= xi < w - 1 and 0 <= yi < h - 1):
            fail["S1_nearest3x3"][i] = "corner_at_border"
            fail["S2_affine11"][i] = "corner_at_border"
            continue
        # S0 strict bilinear
        if valid[yi:yi + 2, xi:xi + 2].all():
            dx, dy = x - xi, y - yi
            wt = np.array([[(1 - dx) * (1 - dy), dx * (1 - dy)], [(1 - dx) * dy, dx * dy]])
            out["S0_bilinear"][i] = np.sum(xyz[yi:yi + 2, xi:xi + 2] * wt[..., None], axis=(0, 1))
        # S1 nearest valid within 3x3
        ys = slice(max(0, yi - 1), min(h, yi + 2))
        xs = slice(max(0, xi - 1), min(w, xi + 2))
        pm = valid[ys, xs]
        if pm.any():
            yy, xx = np.mgrid[ys, xs]
            d2 = (yy - y) ** 2 + (xx - x) ** 2
            d2[~pm] = np.inf
            j = np.argmin(d2)
            out["S1_nearest3x3"][i] = xyz[ys, xs].reshape(-1, 3)[j]
        else:
            fail["S1_nearest3x3"][i] = "hole_no_valid_in_3x3"
        # S2 robust local affine patch over 11x11
        ys2 = slice(max(0, yi - 5), min(h, yi + 6))
        xs2 = slice(max(0, xi - 5), min(w, xi + 6))
        yy2, xx2 = np.mgrid[ys2, xs2]
        pm2 = valid[ys2, xs2]
        if pm2.sum() < AFFINE_MIN_VALID:
            fail["S2_affine11"][i] = "insufficient_valid_in_11x11"
            continue
        A = np.stack([xx2[pm2] - x, yy2[pm2] - y, np.ones(pm2.sum())], axis=1)
        B = xyz[ys2, xs2][pm2]
        coef, *_ = np.linalg.lstsq(A, B, rcond=None)
        wgt = np.ones(len(B))
        for _ in range(2):
            r = B - A @ coef
            rs = np.sqrt((r ** 2).sum(1))
            scale = np.median(rs) * 1.4826 + 1e-9
            wgt = np.minimum(1.0, (2.5 * scale) / np.maximum(rs, 1e-9))
            Aw = A * wgt[:, None]
            # Retired, ER-05: RHS is A^T W^2 B (weights applied twice); correct WLS is A^T W B.
            # Left as is to reproduce E07; the corrected solve lives in sl_native_residual_all_history.py.
            coef, *_ = np.linalg.lstsq(Aw.T @ A, Aw.T @ (B * wgt[:, None]), rcond=None)
        rms = float(np.sqrt(np.median(((B - A @ coef) ** 2).sum(1))))
        if rms > AFFINE_RMS_FAIL_MM:
            fail["S2_affine11"][i] = "mixed_depth_window_rms_gt_1mm"  # legacy label (ER-05): mostly a double-weighting artefact, not mixed depth
            continue
        out["S2_affine11"][i] = coef[2]  # value at (x,y): the constant term
    return out, fail


def robust_plane(points):
    """IRLS plane fit; returns center, normal, signed residuals (nan if <3 pts)."""
    good = np.isfinite(points).all(1)
    p = points[good]
    res = np.full(len(points), np.nan)
    if len(p) < 3:
        return np.full(3, np.nan), np.full(3, np.nan), res
    center = p.mean(0)
    wgt = np.ones(len(p))
    normal = None
    for _ in range(3):
        _, _, vh = np.linalg.svd((p - center) * wgt[:, None], full_matrices=False)
        normal = vh[-1]
        r = (p - center) @ normal
        scale = np.median(np.abs(r)) * 1.4826 + 1e-9
        wgt = np.minimum(1.0, (2.0 * scale) / np.maximum(np.abs(r), 1e-9))
        center = (p * wgt[:, None]).sum(0) / wgt.sum()
    res[good] = (p - center) @ normal
    return center, normal, res


def grid_basis(points, row_col, pattern_rc):
    """Robust 3D direction of increasing column / row from valid adjacent pairs."""
    nr, nc = pattern_rc
    lut = {}
    for i, (r, c) in enumerate(row_col):
        lut[(r, c)] = points[i]
    vecs_c, vecs_r = [], []
    for (r, c), p in lut.items():
        for (rr, cc), acc in (((r, c + 1), vecs_c), ((r + 1, c), vecs_r)):
            q = lut.get((rr, cc))
            if q is not None and np.isfinite(p).all() and np.isfinite(q).all():
                d = q - p
                n = np.linalg.norm(d)
                if n > 1e-6:
                    acc.append(d / n)
    out = []
    for v in (vecs_c, vecs_r):
        if not v:
            out.append(np.full(3, np.nan))
            continue
        v = np.asarray(v)
        m = v[np.argmax(np.abs(v @ v.mean(0)))]  # robust-ish representative
        m = v.mean(0)
        m /= np.linalg.norm(m) + 1e-12
        out.append(m)
    return out  # e_c, e_r


def split_half_corr(maps, rng, n_splits=N_SPLITS):
    """maps: (n_frames, n_cells) with NaN. Mean Pearson corr between split means."""
    n = len(maps)
    if n < 6:
        return np.nan
    corrs = []
    for _ in range(n_splits):
        idx = rng.permutation(n)
        a, b = maps[idx[: n // 2]], maps[idx[n // 2:]]
        ma = np.nanmean(a, 0)
        mb = np.nanmean(b, 0)
        ok = np.isfinite(ma) & np.isfinite(mb)
        if ok.sum() < 8:
            continue
        va, vb = ma[ok] - ma[ok].mean(), mb[ok] - mb[ok].mean()
        denom = np.linalg.norm(va) * np.linalg.norm(vb)
        if denom > 0:
            corrs.append(float(va @ vb / denom))
    return float(np.mean(corrs)) if corrs else np.nan


def per_frame_metrics(xyz_s, row_col, pattern_rc):
    """Adjacent-length median, endpoint pitch, mean Z for one frame's sampled XYZ."""
    nr, nc = pattern_rc
    lut = {}
    for i, (r, c) in enumerate(row_col):
        lut[(r, c)] = xyz_s[i]
    adj, rows_w, cols_h = [], {}, {}
    for (r, c), p in lut.items():
        q = lut.get((r, c + 1))
        if q is not None and np.isfinite(p).all() and np.isfinite(q).all():
            adj.append(np.linalg.norm(q - p))
    for r in range(nr):
        p, q = lut.get((r, 0)), lut.get((r, nc - 1))
        if p is not None and q is not None and np.isfinite(p).all() and np.isfinite(q).all():
            rows_w[r] = np.linalg.norm(q - p) / (nc - 1)
    for c in range(nc):
        p, q = lut.get((0, c)), lut.get((nr - 1, c))
        if p is not None and q is not None and np.isfinite(p).all() and np.isfinite(q).all():
            cols_h[c] = np.linalg.norm(q - p) / (nr - 1)
    pitch = list(rows_w.values()) + list(cols_h.values())
    z = xyz_s[:, 2]
    return dict(adj_median=float(np.median(adj)) if adj else np.nan,
                endpoint_pitch=float(np.mean(pitch)) if pitch else np.nan,
                mean_z=float(np.nanmean(z)),
                n_valid=int(np.isfinite(xyz_s).all(1).sum()))


def stats_dict(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "median": float(np.median(x)), "mean": float(x.mean()),
            "p05": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95)),
            "min": float(x.min()), "max": float(x.max())}


def analyze_dataset(ds, args, rng):
    sl_dir = Path(args.sl_root) / ds / "sl_native"
    bpf = pd.read_csv(Path(args.evidence) / "board_per_frame.csv")
    setname = PRIMARY_SETS[ds]
    sub = bpf[(bpf["dataset"] == ds) & (bpf["set"] == setname)]
    frames = []
    s0_check_max = 0.0
    for _, row in sub.iterrows():
        key = row["key"]
        stem = key.split("/")[1]
        npz_path = sl_dir / f"{setname}__{stem}.npz"
        if not npz_path.exists():
            continue
        d = np.load(npz_path)
        gray_prefix = str(resolve_runtime_path(row["source_gray"]))[:-4]
        xyz, valid = load_xyz(gray_prefix)
        gray = plt.imread(str(resolve_runtime_path(row["source_gray"])))
        xy = d["pixel_xy"]
        samples, fails = sample_strategies(xyz, valid, xy)
        # verify S0 equals the stored experiment values (cache version lock)
        stored = d["xyz_cache_observed"]
        ok = np.isfinite(stored).all(1) & np.isfinite(samples["S0_bilinear"]).all(1)
        if ok.any():
            s0_check_max = max(s0_check_max, float(np.abs(samples["S0_bilinear"][ok] - stored[ok]).max()))
        # brightness proxy: mean gray in 5x5 around corner
        bright = np.full(len(xy), np.nan)
        h, w = gray.shape[:2]
        for i, (x, y) in enumerate(xy):
            if not np.isfinite([x, y]).all():
                continue
            xi, yi = int(np.floor(x)), int(np.floor(y))
            if 2 <= xi < w - 2 and 2 <= yi < h - 2:
                bright[i] = gray[yi - 2:yi + 3, xi - 2:xi + 3].mean()
        frames.append(dict(key=key, xy=xy, row_col=d["row_col"], pattern_rc=tuple(d["pattern_rc"]),
                           samples=samples, fails=fails, stored=stored,
                           local_invalid=d["local_invalid_fraction_5x5"],
                           local_zspan=d["local_z_span_5x5"], bright=bright,
                           img_hw=(h, w)))
    if not frames:
        return None

    pattern_rc = tuple(int(v) for v in frames[0]["pattern_rc"])
    strategies = ["S0_bilinear", "S1_nearest3x3", "S2_affine11"]

    # per-frame plane fits, metrics, grid basis per strategy
    for f in frames:
        f["plane"] = {}
        f["metrics"] = {}
        f["basis"] = {}
        for s in strategies:
            pts = f["samples"][s]
            center, normal, res = robust_plane(pts)
            f["plane"][s] = dict(center=center, normal=normal, res=res)
            f["metrics"][s] = per_frame_metrics(pts, f["row_col"], pattern_rc)
            f["basis"][s] = grid_basis(pts, f["row_col"], pattern_rc)

    # canonical orientation on S0: reference = most frontal frame
    nr, nc = pattern_rc
    frontal = [abs(f["plane"]["S0_bilinear"]["normal"][2]) if np.isfinite(f["plane"]["S0_bilinear"]["normal"]).all() else 0
               for f in frames]
    ref = int(np.argmax(frontal))
    e_c_ref, e_r_ref = frames[ref]["basis"]["S0_bilinear"]
    for f in frames:
        e_c, e_r = f["basis"]["S0_bilinear"]
        flip = bool(np.isfinite(e_c).all() and np.isfinite(e_c_ref).all() and e_c @ e_c_ref < 0)
        f["flip180"] = flip
        rc = f["row_col"]
        f["canon_rc"] = np.stack([nr - 1 - rc[:, 0], nc - 1 - rc[:, 1]], 1) if flip else rc
        e_c2, e_r2 = grid_basis(f["samples"]["S0_bilinear"], f["canon_rc"], pattern_rc)
        f["orientation_ok"] = bool(np.isfinite(e_c2).all() and np.isfinite(e_r2).all()
                                   and e_c2 @ e_c_ref > 0 and e_r2 @ e_r_ref > 0)

    # residual tables per strategy
    results = {"dataset": ds, "set": setname, "n_frames": len(frames),
               "s0_recompute_max_abs_diff_mm": s0_check_max,
               "reference_frame": frames[ref]["key"], "pattern_rc": list(pattern_rc)}
    corner_tables = {}
    for s in strategies:
        rows = []
        for fi, f in enumerate(frames):
            res = f["plane"][s]["res"]
            nval = np.isfinite(res).sum()
            for i in range(len(res)):
                r, c = f["canon_rc"][i]
                rows.append(dict(frame=fi, key=f["key"], corner_r=int(r), corner_c=int(c),
                                 res=res[i], x=f["xy"][i, 0], y=f["xy"][i, 1],
                                 z=f["samples"][s][i, 2] if np.isfinite(f["samples"][s][i]).all() else np.nan,
                                 bright=f["bright"][i], local_invalid=f["local_invalid"][i],
                                 local_zspan=f["local_zspan"][i],
                                 frame_mean_z=f["metrics"][s]["mean_z"],
                                 frame_tilt_deg=float(np.degrees(np.arccos(np.clip(
                                     abs(f["plane"][s]["normal"][2]) if np.isfinite(f["plane"][s]["normal"]).all() else np.nan, 0, 1)))),
                                 frame_valid=int(nval), orientation_ok=f["orientation_ok"]))
        corner_tables[s] = pd.DataFrame(rows)

    # sampling comparison
    comp = {}
    for s in ("S1_nearest3x3", "S2_affine11"):
        dz, d3 = [], []
        for f in frames:
            a, b = f["samples"][s], f["samples"]["S0_bilinear"]
            ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
            dz.extend((a[ok, 2] - b[ok, 2]).tolist())
            d3.extend(np.linalg.norm(a[ok] - b[ok], axis=1).tolist())
        comp[s] = dict(delta_z_mm=stats_dict(dz), delta_3d_mm=stats_dict(d3),
                       per_frame_pitch_delta_mm=stats_dict([f["metrics"][s]["endpoint_pitch"] - f["metrics"]["S0_bilinear"]["endpoint_pitch"] for f in frames]),
                       per_frame_plane_rms_delta_mm=None,
                       per_frame_mean_z_delta_mm=stats_dict([f["metrics"][s]["mean_z"] - f["metrics"]["S0_bilinear"]["mean_z"] for f in frames]))
    rms_deltas = {}
    for s in strategies:
        vals = []
        for f in frames:
            res = f["plane"][s]["res"]
            v = res[np.isfinite(res)]
            vals.append(np.sqrt(np.mean(v ** 2)) if len(v) else np.nan)
        rms_deltas[s] = vals
    for s in ("S1_nearest3x3", "S2_affine11"):
        comp[s]["per_frame_plane_rms_delta_mm"] = stats_dict(np.asarray(rms_deltas[s]) - np.asarray(rms_deltas["S0_bilinear"]))
    results["plane_rms_per_frame_mm"] = {s: stats_dict(v) for s, v in rms_deltas.items()}
    results["endpoint_pitch_per_frame_mm"] = {s: stats_dict([f["metrics"][s]["endpoint_pitch"] for f in frames]) for s in strategies}
    results["valid_corners_per_frame"] = {s: stats_dict([f["metrics"][s]["n_valid"] for f in frames]) for s in strategies}
    results["sampling_comparison_vs_S0"] = comp
    fail_counts = {}
    for s in ("S1_nearest3x3", "S2_affine11"):
        labels = np.concatenate([f["fails"][s] for f in frames])
        u, cts = np.unique(labels, return_counts=True)
        fail_counts[s] = dict(zip(u.tolist(), cts.astype(int).tolist()))
    results["sampling_failure_counts"] = fail_counts

    # attribution tests per strategy S0 and S2
    attrib = {}
    for s in ("S0_bilinear", "S2_affine11"):
        tab = corner_tables[s]
        tab = tab[np.isfinite(tab["res"]) & tab["orientation_ok"] & (tab["frame_valid"] >= MIN_VALID_FOR_PLANE)]
        if tab.empty:
            attrib[s] = dict(note="insufficient data")
            continue
        nr_, nc_ = pattern_rc
        nframes = tab["frame"].nunique()
        # board map: frame x 88 grid of residuals
        board_maps = np.full((nframes, nr_ * nc_), np.nan)
        # sensor map: frame x cells
        h0, w0 = frames[0]["img_hw"]
        cells_x = np.clip((tab["x"] / w0 * SENSOR_CELLS).astype(int), 0, SENSOR_CELLS - 1)
        cells_y = np.clip((tab["y"] / h0 * SENSOR_CELLS).astype(int), 0, SENSOR_CELLS - 1)
        tab = tab.assign(cell=cells_y * SENSOR_CELLS + cells_x)
        frame_ids = sorted(tab["frame"].unique())
        fi_map = {f: i for i, f in enumerate(frame_ids)}
        for (fi, r, c, resv) in zip(tab["frame"], tab["corner_r"], tab["corner_c"], tab["res"]):
            board_maps[fi_map[fi], r * nc_ + c] = resv
        ncells = SENSOR_CELLS ** 2
        cell_sum = np.zeros((nframes, ncells))
        cell_cnt = np.zeros((nframes, ncells), dtype=np.int64)
        for (fi, cell, resv) in zip(tab["frame"], tab["cell"], tab["res"]):
            i = fi_map[fi]
            cell_sum[i, int(cell)] += resv
            cell_cnt[i, int(cell)] += 1
        sensor_maps = np.where(cell_cnt > 0, cell_sum / np.maximum(cell_cnt, 1), np.nan)

        obs_board = split_half_corr(board_maps, rng)
        obs_sensor = split_half_corr(sensor_maps, rng)
        # permutation nulls: shuffle labels within frame
        null_board, null_sensor = [], []
        for _ in range(N_PERMS):
            bm = np.empty_like(board_maps)
            for i in range(len(bm)):
                rowv = board_maps[i]
                ok = np.isfinite(rowv)
                rowv2 = rowv.copy()
                rowv2[ok] = rowv[ok][rng.permutation(ok.sum())]
                bm[i] = rowv2
            null_board.append(split_half_corr(bm, rng, 60))
            sm = np.empty_like(sensor_maps)
            for i in range(len(sm)):
                rowv = sensor_maps[i]
                ok = np.isfinite(rowv)
                rowv2 = rowv.copy()
                rowv2[ok] = rowv[ok][rng.permutation(ok.sum())]
                sm[i] = rowv2
            null_sensor.append(split_half_corr(sm, rng, 60))
        null_board = np.asarray(null_board)
        null_sensor = np.asarray(null_sensor)
        p_board = float((np.sum(null_board >= obs_board) + 1) / (np.sum(np.isfinite(null_board)) + 1))
        p_sensor = float((np.sum(null_sensor >= obs_sensor) + 1) / (np.sum(np.isfinite(null_sensor)) + 1))

        # partial: remove the other factor's pooled mean, retest
        corner_mean = np.nanmean(board_maps, 0)
        cell_mean = np.nanmean(sensor_maps, 0)
        res_board_adj = tab["res"].to_numpy() - cell_mean[tab["cell"].to_numpy()]
        res_sensor_adj = tab["res"].to_numpy() - corner_mean[tab["corner_r"].to_numpy() * nc_ + tab["corner_c"].to_numpy()]
        ba = np.full((nframes, nr_ * nc_), np.nan)
        sa_sum = np.zeros((nframes, ncells))
        sa_cnt = np.zeros((nframes, ncells), dtype=np.int64)
        for k, (fi, r, c, cell) in enumerate(zip(tab["frame"], tab["corner_r"], tab["corner_c"], tab["cell"])):
            i = fi_map[fi]
            ba[i, r * nc_ + c] = res_board_adj[k]
            sa_sum[i, int(cell)] += res_sensor_adj[k]
            sa_cnt[i, int(cell)] += 1
        sa = np.where(sa_cnt > 0, sa_sum / np.maximum(sa_cnt, 1), np.nan)
        obs_board_adj = split_half_corr(ba, rng)
        obs_sensor_adj = split_half_corr(sa, rng)

        # sign consistency per corner
        sign_cons = []
        for ci in range(nr_ * nc_):
            v = board_maps[:, ci]
            v = v[np.isfinite(v)]
            if len(v) >= 10:
                m = np.nanmean(board_maps[:, ci])
                sign_cons.append(float(np.mean(np.sign(v) == np.sign(m))))
        # strata: z half / tilt half
        strata = {}
        for name, col in (("z", "frame_mean_z"), ("tilt", "frame_tilt_deg")):
            med = tab[col].median()
            for label, mask in (("low", tab[col] <= med), ("high", tab[col] > med)):
                t2 = tab[mask]
                bm2 = np.full((nframes, nr_ * nc_), np.nan)
                for (fi, r, c, resv) in zip(t2["frame"], t2["corner_r"], t2["corner_c"], t2["res"]):
                    bm2[fi_map[fi], r * nc_ + c] = resv
                strata[f"board_split_{name}_{label}"] = split_half_corr(bm2, rng, 100)
        # residual vs quality proxies
        qual = {}
        for col in ("bright", "local_invalid", "local_zspan"):
            v = tab[[col, "res"]].dropna()
            if len(v) > 50:
                qual[f"spearman_absres_vs_{col}"] = float(v[col].rank().corr(v["res"].abs().rank()))
        attrib[s] = dict(
            n_obs=len(tab), n_frames=nframes,
            board_split_half_corr=obs_board, board_null_median=float(np.nanmedian(null_board)),
            board_null_p95=float(np.nanpercentile(null_board, 95)), board_p_value=p_board,
            sensor_split_half_corr=obs_sensor, sensor_null_median=float(np.nanmedian(null_sensor)),
            sensor_null_p95=float(np.nanpercentile(null_sensor, 95)), sensor_p_value=p_sensor,
            board_split_after_removing_sensor_cell_mean=obs_board_adj,
            sensor_split_after_removing_board_corner_mean=obs_sensor_adj,
            corner_sign_consistency=stats_dict(sign_cons),
            strata=strata, quality_correlations=qual,
            board_mean_map=np.nanmean(board_maps, 0).round(4).tolist(),
            cell_mean_map=cell_mean.round(4).tolist(),
            cell_corner_count_map=cell_cnt.sum(0).astype(int).tolist(),
            null_board_samples=null_board[np.isfinite(null_board)].round(4).tolist()[::5],
            null_sensor_samples=null_sensor[np.isfinite(null_sensor)].round(4).tolist()[::5],
        )
    results["attribution"] = attrib

    # figures
    outdir = Path(args.out) / ds
    outdir.mkdir(parents=True, exist_ok=True)
    make_figures(ds, frames, strategies, results, corner_tables, board_maps_shape=(nr, nc), outdir=outdir)

    # save corner tables for reuse
    for s, tab in corner_tables.items():
        tab.to_parquet(outdir / f"corner_residuals_{s}.parquet", index=False)
    return results


def make_figures(ds, frames, strategies, results, corner_tables, board_maps_shape, outdir):
    nr, nc = board_maps_shape
    # 1. sampling comparison
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, s in zip(axes, ("S1_nearest3x3", "S2_affine11")):
        dz = []
        for f in frames:
            a, b = f["samples"][s], f["samples"]["S0_bilinear"]
            ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
            dz.extend((a[ok, 2] - b[ok, 2]).tolist())
        ax.hist(dz, bins=80)
        ax.set_title(f"{ds} ΔZ {s}−S0 (mm)")
        ax.axvline(0, color="k", lw=0.5)
    pitch = {s: [f["metrics"][s]["endpoint_pitch"] for f in frames] for s in strategies}
    axes[2].plot(pitch["S0_bilinear"], np.asarray(pitch["S2_affine11"]) - np.asarray(pitch["S0_bilinear"]), ".")
    axes[2].axhline(0, color="k", lw=0.5)
    axes[2].set_title("per-frame pitch Δ S2−S0 vs S0 (mm)")
    fig.tight_layout()
    fig.savefig(outdir / "sampling_comparison.png", dpi=110)
    plt.close(fig)

    # 2. board mean maps for S0
    attrib = results["attribution"].get("S0_bilinear")
    if attrib and "board_mean_map" in attrib:
        m = np.asarray(attrib["board_mean_map"]).reshape(nr, nc)
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        im = axes[0].imshow(m, cmap="RdBu_r", vmin=-np.nanmax(np.abs(m)), vmax=np.nanmax(np.abs(m)))
        axes[0].set_title(f"{ds} board-coord mean signed residual (mm)\nsplit r={attrib['board_split_half_corr']:.3f} p={attrib['board_p_value']:.4f}")
        fig.colorbar(im, ax=axes[0])
        cm = np.asarray(attrib["cell_mean_map"]).reshape(SENSOR_CELLS, SENSOR_CELLS)
        im2 = axes[1].imshow(cm, cmap="RdBu_r", vmin=-np.nanmax(np.abs(cm)), vmax=np.nanmax(np.abs(cm)))
        axes[1].set_title(f"sensor-cell mean residual (mm)\nsplit r={attrib['sensor_split_half_corr']:.3f} p={attrib['sensor_p_value']:.4f}")
        fig.colorbar(im2, ax=axes[1])
        fig.tight_layout()
        fig.savefig(outdir / "residual_maps_S0.png", dpi=110)
        plt.close(fig)
        # null histograms
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        axes[0].hist(attrib["null_board_samples"], bins=30)
        axes[0].axvline(attrib["board_split_half_corr"], color="r")
        axes[0].set_title("board split-half null vs observed")
        axes[1].hist(attrib["null_sensor_samples"], bins=30)
        axes[1].axvline(attrib["sensor_split_half_corr"], color="r")
        axes[1].set_title("sensor split-half null vs observed")
        fig.tight_layout()
        fig.savefig(outdir / "null_distributions_S0.png", dpi=110)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["20251222", "20251031", "20260526_2"])
    ap.add_argument("--evidence", default="docs/calibration/experiments/20260930_all_sl_datasets")
    ap.add_argument("--sl-root", default='runs/calibration/20260930_all_sl')
    ap.add_argument("--out", default='runs/calibration/20260930_sl_sampling_residuals')
    args = ap.parse_args()
    rng = np.random.default_rng(RNG_SEED)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    all_results = {}
    for ds in args.datasets:
        print(f"== {ds} ==", flush=True)
        res = analyze_dataset(ds, args, rng)
        if res:
            all_results[ds] = res
            s0 = res["attribution"].get("S0_bilinear", {})
            print(f" frames={res['n_frames']} s0_check_max={res['s0_recompute_max_abs_diff_mm']:.2e}")
            print(f" board split r={s0.get('board_split_half_corr')} p={s0.get('board_p_value')} | sensor split r={s0.get('sensor_split_half_corr')} p={s0.get('sensor_p_value')}", flush=True)
    with open(Path(args.out) / "summary.json", "w", encoding="utf-8") as f:
        json.dump(dict(method="Fixed 2D corners from 20260930 experiment NPZ; sampling strategies S0 strict bilinear / S1 nearest-valid-3x3 / S2 robust local affine 11x11; IRLS plane residuals; 180-deg canonicalization vs most frontal frame; split-half repeatability with within-frame label permutation nulls; seed=20260930",
                       boundaries="Plane fit removes global translation/tilt: whole-board Z offset and absolute scale are NOT tested here. Sensor-cell maps use a 6x6 grid over the native SL domain; cell values are equal-weight means of corner residuals within the cell (2026-09-30 fix: the earlier order-dependent running mean was superseded, sensor-side numbers reran). Significance does not identify physical cause (board shape vs board-following reflection; sensor optics vs processing).",
                       results=all_results), f, ensure_ascii=False, indent=1)
    print("wrote", Path(args.out) / "summary.json")


if __name__ == "__main__":
    main()
