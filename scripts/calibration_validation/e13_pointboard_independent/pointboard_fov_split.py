# -*- coding: utf-8 -*-
"""E13 post-hoc FOV split: does the raw->out/img improvement hold across the
pointboard's field-of-view coverage?

Reuses the SAME frozen parameters as pointboard_independent_eval.py (read back
from eval/summary.json -- no refitting here) and the same tracks/npz caches.
Split: dot center-view radius from the geometric image center (512, 384 in
0-based coords of the 1024x768 center view), inner/outer halves at the global
median radius over all gated points.

Point-level descriptive MAE per half + per-sample paired wins (n=36 samples).
Writes eval/fov_split.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import tifffile as tif

from scripts.calibration_validation.common.corner_2x2_half_table import VIEW_IDX  # noqa: E402
from scripts.calibration_validation.common.model_2x2_column import zhat_from_D  # noqa: E402
from scripts.calibration_validation.common.pointboard_independent_eval import (  # noqa: E402
    BRANCHES, DEPTH_GATE, E13, GROUPS, IMG_GROUPS, PB_MIN_VIEWS, PB_RAW,
    block_ids, load_tracks, model_D_at, pb_disp, tracks_to_D, uv_page,
)

CENTER_XY = (512.0, 384.0)  # geometric center of the 1024x768 page, 0-based


def main():
    man = json.loads((E13 / "manifest_e13.json").read_text(encoding="utf-8"))
    summary = json.loads((E13 / "eval" / "summary.json").read_text(encoding="utf-8"))
    uv, _page_of = uv_page()
    pb_fids = man["pb_frames"]
    pkgs = {b: json.loads((E13 / f"package_{b}.json").read_text(encoding="utf-8"))
            for b in BRANCHES}
    off = {b: np.asarray(pkgs[b]["field_off"], float) for b in BRANCHES}
    off_mean = {b: np.asarray(pkgs[b]["field_off_mean_views"], float) for b in BRANCHES}

    tr_pb = {s: load_tracks("pb", s) for s in ("raw",) + IMG_GROUPS}
    disp_pb = {}
    for g, dname in (("raw", "npz_pb36_raw"), ("img_field_pnp", "npz_pb36_field_pnp"),
                     ("img_field_sl", "npz_pb36_field_sl")):
        disp_pb[g] = {fid: np.load(E13 / dname / f"pointboard_{fid}_data.npz")["pred_disp"]
                      .astype(np.float64) for fid in pb_fids}

    fits_tr = summary["fits"]["tracker"]          # "state|branch" -> a_raw/a_out/...
    fits_m_img = summary["fits"]["model_img"]     # branch -> a/c
    pkg_model = summary["fits"]["package_model"]  # branch -> a_raw/a_outcorrected/...

    def ac_of(group, obs, b):
        if group == "raw":
            return (pkg_model[b]["a_raw"], pkg_model[b]["c_raw"]) if obs == "model" else \
                (fits_tr[f"raw|{b}"]["a_raw"], fits_tr[f"raw|{b}"]["c_raw"])
        if group == "out_dspace":
            return (pkg_model[b]["a_outcorrected"], pkg_model[b]["c_outcorrected"]) \
                if obs == "model" else \
                (fits_tr[f"raw|{b}"]["a_out"], fits_tr[f"raw|{b}"]["c_out"])
        gb = group.split("_")[-1]
        return (fits_m_img[gb]["a"], fits_m_img[gb]["c"]) if obs == "model" else \
            (fits_tr[f"{group}|{b}"]["a_raw"], fits_tr[f"{group}|{b}"]["c_raw"])

    # first pass: collect radii over all gated points to fix the global median split
    radii = []
    for fid in pb_fids:
        seeds01 = tr_pb["raw"][fid]["seeds"]
        z_ref = pb_disp.sample_depth(tif.imread(PB_RAW / f"{fid}_z_proj.tif").astype(float),
                                     seeds01)
        gate = np.isfinite(z_ref) & (z_ref >= DEPTH_GATE[0]) & (z_ref <= DEPTH_GATE[1])
        r = np.hypot(seeds01[:, 0] - CENTER_XY[0], seeds01[:, 1] - CENTER_XY[1])
        radii.append(r[gate])
    r_med = float(np.median(np.concatenate(radii)))
    print(f"global median radius: {r_med:.1f} px", flush=True)

    out = {"radius_split_px": r_med, "center_xy_0based": list(CENTER_XY), "cells": {}}
    for group in GROUPS:
        state = group if group in IMG_GROUPS else "raw"
        gb = group.split("_")[-1] if group in IMG_GROUPS else None
        for obs in ("model", "tracker"):
            for b in BRANCHES:
                if group in IMG_GROUPS and b != gb:
                    continue
                a, c = ac_of(group, obs, b)
                per_sample = {}
                for fid in pb_fids:
                    entry = tr_pb[state][fid]
                    seeds01 = entry["seeds"]
                    z_ref = pb_disp.sample_depth(
                        tif.imread(PB_RAW / f"{fid}_z_proj.tif").astype(float), seeds01)
                    gate = (np.isfinite(z_ref) & (z_ref >= DEPTH_GATE[0])
                            & (z_ref <= DEPTH_GATE[1]))
                    if obs == "tracker":
                        D = tracks_to_D(entry["tracks"], uv)
                        if group == "out_dspace":
                            bx, by = block_ids(seeds01 + 1.0)
                            D = D - off[b][bx[:, None], by[:, None],
                                         np.arange(37)[None, :]]
                        Dv = D[:, VIEW_IDX]
                        nv = np.isfinite(Dv).sum(1)
                        with np.errstate(invalid="ignore"):
                            Dm = np.where(nv >= PB_MIN_VIEWS - 1,
                                          np.nanmean(Dv, axis=1), np.nan)
                        # np.where evaluates nanmean regardless; silence empty-slice warn
                        Dm = np.where(nv >= PB_MIN_VIEWS - 1, Dm, np.nan)
                    else:
                        Dm = model_D_at(disp_pb[state][fid], seeds01)
                        if group == "out_dspace":
                            bx, by = block_ids(seeds01 + 1.0)
                            Dm = Dm - off_mean[b][bx, by]
                    z_hat = zhat_from_D(Dm, a, c)
                    m = gate & np.isfinite(z_hat)
                    r = np.hypot(seeds01[:, 0] - CENTER_XY[0], seeds01[:, 1] - CENTER_XY[1])
                    err = np.abs(z_hat[m] - z_ref[m])
                    rh = r[m]
                    per_sample[fid] = dict(
                        inner_mae=float(np.mean(err[rh <= r_med])) if (rh <= r_med).any()
                        else None,
                        outer_mae=float(np.mean(err[rh > r_med])) if (rh > r_med).any()
                        else None,
                        n_inner=int((rh <= r_med).sum()), n_outer=int((rh > r_med).sum()))
                tag = f"{group}|{obs}|{b}"
                inn = [v["inner_mae"] for v in per_sample.values() if v["inner_mae"] is not None]
                outr = [v["outer_mae"] for v in per_sample.values() if v["outer_mae"] is not None]
                out["cells"][tag] = dict(
                    inner=dict(n_samples=len(inn), sample_mae_mean=float(np.mean(inn))),
                    outer=dict(n_samples=len(outr), sample_mae_mean=float(np.mean(outr))))
                print(f"{tag}: inner {np.mean(inn):.3f}  outer {np.mean(outr):.3f} mm",
                      flush=True)
                # stash per-sample for the wins pass
                out["cells"][tag]["per_sample"] = per_sample

    # paired wins: img/out vs raw per half (sample-level, same observer+branch)
    wins = {}
    for obs in ("model", "tracker"):
        for b in BRANCHES:
            for gnew in ("out_dspace", f"img_field_{b}"):
                ta = out["cells"].get(f"raw|{obs}|{b}")
                tb = out["cells"].get(f"{gnew}|{obs}|{b}")
                if not ta or not tb:
                    continue
                for half in ("inner", "outer"):
                    da, db = [], []
                    for fid in pb_fids:
                        va = ta["per_sample"][fid][f"{half}_mae"]
                        vb = tb["per_sample"][fid][f"{half}_mae"]
                        if va is not None and vb is not None:
                            da.append(va)
                            db.append(vb)
                    da, db = np.asarray(da), np.asarray(db)
                    wins[f"{gnew} - raw | {obs}|{b} | {half}"] = dict(
                        n=int(len(da)), mean=float(np.mean(db - da)),
                        median=float(np.median(db - da)), wins=int((db < da).sum()))
    out["wins"] = wins
    for k, v in wins.items():
        print(f"{k}: mean {v['mean']:+.3f} wins {v['wins']}/{v['n']}", flush=True)

    # strip bulky per_sample from json? keep: 36 samples x 12 tags is small
    with open(E13 / "eval" / "fov_split.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=str)
    print("wrote", E13 / "eval" / "fov_split.json", flush=True)


if __name__ == "__main__":
    main()
