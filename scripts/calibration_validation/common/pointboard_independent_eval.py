# -*- coding: utf-8 -*-
"""E13: pointboard independent-scene validation of the frozen checkerboard packages
(dataset 20251222).

Scene independence: the pointboard (dot grid on the checkerboard's back side, 36
samples with SL/mpdat z_proj sidecars) never participated in any E09-E12 field or
A/C fit. Candidate packages are fitted on ALL 43 checkerboard frames and frozen by
pointboard_independent_package.py; here they are applied to pointboard without
refitting any parameter on it.

Observers (same observer for calibration and test within each row):
  * model  : V6 disparity map sampled at dot/corner center-view positions;
  * tracker: center-seeded correlation-shift tracker (archived pointboard probe
    implementation loaded from archive/pointboard_probe under the original module
    names) measuring per-view disparity of dots (pointboard) and of production
    corner positions (checkerboard, for ITS OWN A/C calibration -- tracker bias
    cancels because calib and test use the same tracker).

Groups:
  raw          : raw prefield stacks (model npz from the A1003 pb36_raw run);
  out_dspace   : output-domain correction on raw observations -- tracker per-view
                 D -= off[bx,by,v]; model D -= off_mean[bx,by] (E11 view-mean
                 aggregation); frozen corrected A/C; no new inference;
  img_field_*  : image-domain warped stacks (minimal-displacement candidate field,
                 production warp semantics), model re-inferred on A1003, tracker
                 re-run locally; A/C fitted on same-field checkerboard inputs.

Branches pnp/sl: which checkerboard reference fitted the field and A/C. The
pointboard reference is the SL/mpdat z_proj only (single reference family; the dot
grid has no trusted absolute metric geometry for a PnP branch) -- branch
differences here reflect calibration-fit differences, not two independent
pointboard references. Stated boundary.

Statistical unit = independent sample (n=36). Pointwise triple reported separately.

Stages: --stage track (local tracks -> tracks/*.npz cache) |
        --stage eval  (needs model npz caches; writes summary.json/per_sample.csv/figs)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.optimize
import scipy.stats
import tifffile as tif
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.calibration_validation.common.corner_2x2_half_table import (  # noqa: E402
    CENTER_LOCAL, EXPECTED_MAE, FIELD_CAL, MODELS, OBS, SL_DIR, VIEW_IDX,
    block_ids, compute_D, fit_curve, load_observer, load_references,
)
from scripts.calibration_validation.common.model_2x2_column import bilinear_sample, sample_model_D, zhat_from_D  # noqa: E402
from scripts.calibration_validation.common.image_domain_field_eval import MIN_VIEWS_CORNER  # noqa: E402
from scripts.calibration_validation.common.image_domain_field_stacks import SOURCE81  # noqa: E402

E13 = Path('runs/calibration/20261004_pointboard_independent')
CB_RAW = Path(r"D:\BBNC\Dataset\20251222\checkboard_remap")
PB_RAW = Path(r"D:\BBNC\Dataset\20251222\pointboard_remap")
ARCHIVE = Path("archive/pointboard_probe").resolve()
DEPTH_GATE = (1000.0, 2600.0)
PB_MIN_VIEWS = 8          # probe default (including center view)
PB_MIN_POINTS = 12        # min usable tracks per sample
TRACK_PARAMS = dict(template_radius=10, search_radius=20,
                    score_threshold=0.35, peak_gap_threshold=0.015)
IMG_GROUPS = ("img_field_pnp", "img_field_sl")
TRACK_STATES = ("raw", "img_field_pnp", "img_field_sl")   # out_dspace reuses raw tracks
BRANCHES = ("pnp", "sl")
GROUPS = ("raw", "out_dspace") + IMG_GROUPS


def load_archived(name):
    spec = importlib.util.spec_from_file_location(name, ARCHIVE / f"pointboard_probe__{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


det_probe = load_archived("pointboard_detection_probe")
pb_disp = load_archived("pointboard_disparity_validation")
pb_fcorr = load_archived("pointboard_field_correction_validation")
pb_corr = load_archived("pointboard_corr_shift_validation")


def manifest():
    return json.loads((E13 / "manifest_e13.json").read_text(encoding="utf-8"))


def uv_page():
    man = manifest()
    uv = np.asarray(man["uv_offsets_vu"], float)
    page_of = [SOURCE81.index([int(dv), int(du)]) for dv, du in uv]
    return uv, page_of


# ------------------------------------------------------------------- tracking

def track_stack(stack, seeds01, page_of):
    """Center-seeded corr-shift tracking over the 37 circle views.
    seeds01 (N,2) 0-based -> tracks (N,37,2) 0-based, median-shift filtered."""
    center = stack[page_of[CENTER_LOCAL]]
    n = len(seeds01)
    tracks = np.full((n, 37, 2), np.nan, np.float32)
    scores = np.full((n, 37), np.nan, np.float32)
    gaps = np.full((n, 37), np.nan, np.float32)
    tracks[:, CENTER_LOCAL] = seeds01
    scores[:, CENTER_LOCAL] = 1.0
    gaps[:, CENTER_LOCAL] = np.inf
    for v in range(37):
        if v == CENTER_LOCAL:
            continue
        t, s, g = pb_corr.correlate_view(center, stack[page_of[v]], seeds01, **TRACK_PARAMS)
        tracks[:, v, :] = t
        scores[:, v] = s
        gaps[:, v] = g
    return pb_corr.filter_tracks_by_view_shift(tracks, scores, gaps, CENTER_LOCAL)


def stack_path(state, scene, fid):
    if state == "raw":
        return (CB_RAW if scene == "cb" else PB_RAW) / f"{fid}.tif"
    branch = state.split("_")[-1]
    base = E13 / "stacks_local" / (f"cb43full_field_{branch}" if scene == "cb"
                                   else f"pb36_field_{branch}")
    return base / ("checkerboard" if scene == "cb" else "pointboard") / f"{fid}.tif"


def run_tracking():
    man = manifest()
    _uv, page_of = uv_page()
    _keys43, boards, _uv2, _chk = load_observer(FIELD_CAL)
    cache_dir = E13 / "tracks"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for scene, fids in (("cb", man["cb_frames"]), ("pb", man["pb_frames"])):
        for state in TRACK_STATES:
            out = cache_dir / f"tracks_{scene}_{state}.npz"
            if out.exists():
                print(f"cached: {out.name}", flush=True)
                continue
            payload = {}
            for bi, fid in enumerate(fids):
                stack = tif.imread(stack_path(state, scene, fid))
                if scene == "cb":
                    seeds01 = boards[bi][:, :, CENTER_LOCAL].astype(np.float32) - 1.0
                else:
                    seeds01, _rc, _rms, _sp = pb_disp.detect_view_points(stack[page_of[CENTER_LOCAL]])
                tracks, scores, gaps = track_stack(stack, seeds01, page_of)
                payload[f"{fid}__tracks"] = tracks
                payload[f"{fid}__scores"] = scores
                payload[f"{fid}__gaps"] = gaps
                payload[f"{fid}__seeds"] = seeds01
                n_ok = int((np.isfinite(tracks).all(2).sum(1) >= PB_MIN_VIEWS).sum())
                print(f"{scene}/{state}/{fid}: seeds {len(seeds01)} tracked>={PB_MIN_VIEWS}v {n_ok}",
                      flush=True)
            np.savez_compressed(out, **payload)
            print(f"wrote {out.name}", flush=True)


def tracks_to_D(tracks, uv):
    """(N,37,2) 0-based tracks -> (N,37) production-convention disparity."""
    return compute_D(tracks.astype(float).transpose(0, 2, 1), uv)


def load_tracks(scene, state):
    z = np.load(E13 / "tracks" / f"tracks_{scene}_{state}.npz")
    out = {}
    for key in z.files:
        fid, kind = key.split("__")
        out.setdefault(fid, {})[kind] = z[key]
    return out


# ------------------------------------------------------------------- evaluation

def model_D_at(disp_map, xy01):
    """0-based point coords -> MATLAB-sign model D (legacy-sign flip, bilinear)."""
    vals = np.full(len(xy01), np.nan)
    ok = np.isfinite(xy01).all(1)
    vals[ok] = [-bilinear_sample(disp_map, float(x), float(y)) for x, y in xy01[ok]]
    return vals


def run_eval(outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    man = manifest()
    uv, _page_of = uv_page()
    refs5, fold_of, sanity = load_references(MODELS, OBS, SL_DIR)
    print(f"reference sanity: {sanity:.3f} mm (expect ~{EXPECTED_MAE})", flush=True)
    keys43, boards, uv_mat, disp_check = load_observer(FIELD_CAL)
    assert np.allclose(uv, uv_mat)
    pkgs = {b: json.loads((E13 / f"package_{b}.json").read_text(encoding="utf-8"))
            for b in BRANCHES}
    off = {b: np.asarray(pkgs[b]["field_off"], float) for b in BRANCHES}          # (4,3,37)
    off_mean = {b: np.asarray(pkgs[b]["field_off_mean_views"], float) for b in BRANCHES}

    # ---------------- checkerboard frames: perms + reference getters (own-fold)
    cb_fids = man["cb_frames"]
    perm_of = {}
    for bi, fid in enumerate(cb_fids):
        key = f"checkerboard/{fid}"
        ref = refs5[(fold_of[key], key)]
        pts = boards[bi][:, :, CENTER_LOCAL]
        cost = np.linalg.norm(pts[:, None, :] - ref["xy"][None, :, :], axis=2)
        cost[~np.isfinite(cost)] = 1e6
        rows, cols = scipy.optimize.linear_sum_assignment(cost)
        perm_of[fid] = cols[np.argsort(rows)]

    def ref_z(fid, branch):
        key = f"checkerboard/{fid}"
        return refs5[(fold_of[key], key)][f"{branch}_z"][perm_of[fid]]

    def ref_mask(fid):
        key = f"checkerboard/{fid}"
        return refs5[(fold_of[key], key)]["valid_mask"][perm_of[fid]]

    # ---------------- tracker A/C fits on checkerboard (all 43, frozen)
    tr_cb = {s: load_tracks("cb", s) for s in TRACK_STATES}
    fits_tr = {}
    track_anchor = {}
    for state in TRACK_STATES:
        for b in BRANCHES:
            D_all, z_all, xy_all = [], [], []
            for fid in cb_fids:
                tracks = tr_cb[state][fid]["tracks"]
                D = tracks_to_D(tracks, uv)                      # (88,37)
                z = ref_z(fid, b)
                okm = ref_mask(fid) if b == "sl" else np.ones(88, bool)
                D_all.append(D)
                z_all.append(np.where(okm, z, np.nan))
                xy01 = tr_cb[state][fid]["seeds"]                # production order, 0-based
                xy_all.append(xy01 + 1.0)                        # block_ids wants 1-based
            D_cat = np.concatenate(D_all)
            z_cat = np.concatenate(z_all)
            xy_cat = np.concatenate(xy_all)
            bx, by = block_ids(xy_cat)
            ok = np.isfinite(z_cat)
            a_raw, c_raw, n_raw, rms_raw = fit_curve(np.repeat(z_cat, 37)[np.repeat(ok, 37)],
                                                     D_cat.ravel()[np.repeat(ok, 37)])
            D_corr = D_cat - off[b][bx, by, :]
            a_out, c_out, n_out, rms_out = fit_curve(np.repeat(z_cat, 37)[np.repeat(ok, 37)],
                                                     D_corr.ravel()[np.repeat(ok, 37)])
            fits_tr[(state, b)] = dict(a_raw=a_raw, c_raw=c_raw, n_raw=n_raw, rms_raw=rms_raw,
                                       a_out=a_out, c_out=c_out, n_out=n_out, rms_out=rms_out)
            print(f"tracker fit {state}/{b}: raw rms {rms_raw:.4f} out rms {rms_out:.4f}",
                  flush=True)

    # tracker-vs-corner D anchor (raw state): production corner D vs tracker D
    keys43_order = [f"checkerboard/{f}" for f in cb_fids]
    assert keys43_order == keys43
    diffs = []
    for bi, fid in enumerate(cb_fids):
        D_tr = tracks_to_D(tr_cb["raw"][fid]["tracks"], uv)
        D_pr = compute_D(boards[bi].astype(float), uv)           # boards already (88,2,37)
        m = np.isfinite(D_tr) & np.isfinite(D_pr)
        diffs.append(np.abs(D_tr[m] - D_pr[m]))
    track_anchor["tracker_vs_production_corner_D_median_abs_px"] = float(
        np.median(np.concatenate(diffs)))

    # ---------------- model A/C for image-domain groups (cb43full warped npz)
    fits_m_img = {}
    for b in BRANCHES:
        npz_dir = E13 / f"npz_cb43full_field_{b}"
        D_all, z_all = [], []
        for fid in cb_fids:
            p = npz_dir / f"checkerboard_{fid}_data.npz"
            if not p.exists():
                raise FileNotFoundError(p)
            d = np.load(p)["pred_disp"].astype(np.float64)
            bi = cb_fids.index(fid)
            xy_mat = boards[bi][:, :, CENTER_LOCAL]              # center unwarped
            Dm = sample_model_D(d, xy_mat)
            z = ref_z(fid, b)
            okm = ref_mask(fid) if b == "sl" else np.ones(88, bool)
            D_all.append(Dm)
            z_all.append(np.where(okm, z, np.nan))
        D_cat = np.concatenate(D_all)
        z_cat = np.concatenate(z_all)
        ok = np.isfinite(z_cat)
        a, c, n, rms = fit_curve(z_cat[ok], D_cat[ok])
        fits_m_img[b] = dict(a=a, c=c, n=n, rms=rms)
        print(f"model img fit {b}: rms {rms:.4f}", flush=True)

    # ---------------- pointboard evaluation
    pb_fids = man["pb_frames"]
    tr_pb = {s: load_tracks("pb", s) for s in TRACK_STATES}
    disp_pb = {}
    for g, dname in (("raw", "npz_pb36_raw"), ("img_field_pnp", "npz_pb36_field_pnp"),
                     ("img_field_sl", "npz_pb36_field_sl")):
        dd = {}
        for fid in pb_fids:
            p = E13 / dname / f"pointboard_{fid}_data.npz"
            if not p.exists():
                raise FileNotFoundError(p)
            dd[fid] = np.load(p)["pred_disp"].astype(np.float64)
        disp_pb[g] = dd
        print(f"model npz loaded: {g} ({len(dd)} samples)", flush=True)

    def group_state_branch(group):
        """group -> (tracker/model stack state, branch)."""
        if group in IMG_GROUPS:
            return group, group.split("_")[-1]
        return "raw", None  # raw/out: branch only changes A/C + correction

    results, per_sample_rows, zstore = {}, [], {}
    coverage = {}
    for group in GROUPS:
        state, gbranch = group_state_branch(group)
        for obs in ("model", "tracker"):
            for b in BRANCHES:
                if group in IMG_GROUPS and b != gbranch:
                    continue
                if group == "raw":
                    if obs == "model":
                        a, c = pkgs[b]["model"]["a_raw"], pkgs[b]["model"]["c_raw"]
                    else:
                        a, c = fits_tr[("raw", b)]["a_raw"], fits_tr[("raw", b)]["c_raw"]
                elif group == "out_dspace":
                    if obs == "model":
                        a, c = (pkgs[b]["model"]["a_outcorrected"],
                                pkgs[b]["model"]["c_outcorrected"])
                    else:
                        a, c = fits_tr[("raw", b)]["a_out"], fits_tr[("raw", b)]["c_out"]
                else:
                    if obs == "model":
                        a, c = fits_m_img[gbranch]["a"], fits_m_img[gbranch]["c"]
                    else:
                        a, c = fits_tr[(state, b)]["a_raw"], fits_tr[(state, b)]["c_raw"]
                zs, zr, xs, sids, pts_per = [], [], [], [], {}
                mad_view = []
                for fid in pb_fids:
                    entry = tr_pb[state][fid]
                    seeds01 = entry["seeds"]
                    zproj = tif.imread(PB_RAW / f"{fid}_z_proj.tif").astype(float)
                    z_ref = pb_disp.sample_depth(zproj, seeds01)
                    gate = np.isfinite(z_ref) & (z_ref >= DEPTH_GATE[0]) & (z_ref <= DEPTH_GATE[1])
                    if obs == "tracker":
                        D = tracks_to_D(entry["tracks"], uv)                 # (N,37)
                        if group == "out_dspace":
                            bx, by = block_ids(seeds01 + 1.0)
                            D = D - off[b][bx[:, None], by[:, None], np.arange(37)[None, :]]
                        Dv = D[:, VIEW_IDX]
                        nv = np.isfinite(Dv).sum(1)
                        Dm = np.where(nv >= PB_MIN_VIEWS - 1, np.nanmean(Dv, axis=1), np.nan)
                        z_hat = zhat_from_D(Dm, a, c)
                        # reference-free scatter: per-view MAD of D
                        vv, _pid, vid = [], None, None
                        nd, pid, vid = pb_disp.compute_norm_disparity(
                            entry["tracks"].astype(np.float32), CENTER_LOCAL, uv.astype(np.float32))
                        mad_view.append(pb_fcorr.grouped_mad(nd, vid))
                    else:
                        Dm = model_D_at(disp_pb[state][fid], seeds01)
                        if group == "out_dspace":
                            bx, by = block_ids(seeds01 + 1.0)
                            Dm = Dm - off_mean[b][bx, by]
                        z_hat = zhat_from_D(Dm, a, c)
                    m = gate & np.isfinite(z_hat)
                    pts_per[fid] = int(m.sum())
                    if m.sum() >= PB_MIN_POINTS:
                        per_sample_rows.append(dict(
                            fid=fid, group=group, observer=obs, branch=b, n=int(m.sum()),
                            mae=float(np.mean(np.abs(z_hat[m] - z_ref[m]))),
                            bias=float(np.mean(z_hat[m] - z_ref[m])),
                            zmed=float(np.median(z_ref[m]))))
                    zs.append(np.where(m, z_hat, np.nan))
                    zr.append(np.where(m, z_ref, np.nan))
                    xs.append(np.where(m, z_ref, np.nan))       # depth grouping by z_ref
                    sids.extend([fid] * int(m.sum()))
                zs = np.concatenate(zs)
                zr = np.concatenate(zr)
                xs = np.concatenate(xs)
                zstore[(group, obs, b)] = (zs, zr, xs)
                coverage[f"{group}|{obs}|{b}"] = dict(points_per_sample=pts_per,
                                                      samples_ge_min=int(np.sum([v >= PB_MIN_POINTS
                                                                                 for v in pts_per.values()])),
                                                      tracker_view_mad_median=(
                                                          float(np.nanmedian(mad_view)) if mad_view else None))
                m = np.isfinite(zs) & np.isfinite(zr)
                dz = zs[m] - zr[m]
                met = dict(n=int(m.sum()), mae=float(np.mean(np.abs(dz))),
                           bias=float(np.mean(dz)),
                           slope_mm_per_m=float(1000 * np.polyfit(zr[m], dz, 1)[0]),
                           p95_abs=float(np.percentile(np.abs(dz), 95)))
                order = np.argsort(xs[m], kind="stable")
                met["mae_by_z_third"] = {f"g{i}": float(np.mean(np.abs(dz)[sel]))
                                         for i, sel in enumerate(np.array_split(order, 3))}
                results[f"{group}|{obs}|{b}"] = met
                print(f"{group}|{obs}|{b}: MAE {met['mae']:.3f} mm (n={met['n']})", flush=True)

    pf = pd.DataFrame(per_sample_rows)
    pf.to_csv(outdir / "per_sample.csv", index=False)

    # ---------------- comparisons (per-sample paired, Wilcoxon, n=36)
    def sample_compare(ga, gb, obs, b):
        a = pf[(pf.group == ga) & (pf.observer == obs) & (pf.branch == b)].set_index("fid")["mae"]
        bb = pf[(pf.group == gb) & (pf.observer == obs) & (pf.branch == b)].set_index("fid")["mae"]
        d = (bb - a).dropna()          # gb - ga; <0 means gb better
        if d.size < 5:
            return dict(n=int(d.size))
        if (d == 0).all():
            return dict(n=int(d.size), mean=0.0, median=0.0, gb_wins=0, wilcoxon_p=float("nan"))
        return dict(n=int(d.size), mean=float(d.mean()), median=float(d.median()),
                    gb_wins=int((d < 0).sum()),
                    wilcoxon_p=float(scipy.stats.wilcoxon(d).pvalue))

    def point_triple(ga, gb, obs, b):
        """Difference direction matches the comparison label and sample_compare:
        value = (gb) - (ga), so negative err_diff_median = second group better."""
        za, zr_a, _ = zstore[(ga, obs, b)]
        zb, _, _ = zstore[(gb, obs, b)]
        m = np.isfinite(za) & np.isfinite(zb) & np.isfinite(zr_a)
        dd = np.abs(zb[m] - zr_a[m]) - np.abs(za[m] - zr_a[m])
        return dict(n=int(m.sum()),
                    err_diff_median=float(np.median(dd)),
                    err_diff_abs_median=float(np.median(np.abs(dd))),
                    pred_depth_absdiff_median=float(np.median(np.abs(za[m] - zb[m]))))

    compares = {}
    for obs in ("model", "tracker"):
        for b in BRANCHES:
            compares[f"out - raw | {obs}|{b}"] = dict(
                sample=sample_compare("raw", "out_dspace", obs, b),
                point=point_triple("raw", "out_dspace", obs, b))
            compares[f"img_field_{b} - raw | {obs}|{b}"] = dict(
                sample=sample_compare("raw", f"img_field_{b}", obs, b),
                point=point_triple("raw", f"img_field_{b}", obs, b))
            compares[f"img_field_{b} - out | {obs}|{b}"] = dict(
                sample=sample_compare("out_dspace", f"img_field_{b}", obs, b),
                point=point_triple("out_dspace", f"img_field_{b}", obs, b))
    for group in GROUPS:
        for b in BRANCHES:
            if (group, "model", b) in zstore and (group, "tracker", b) in zstore:
                compares[f"model - tracker | {group}|{b}"] = dict(
                    sample=sample_compare_obs(group, b, pf),
                    point=point_triple_obs(group, b, zstore))

    # ---------------- common-mask comparison (raw / out / img_field_<branch>)
    common = {}
    for obs in ("model", "tracker"):
        for b in BRANCHES:
            groups_b = ("raw", "out_dspace", f"img_field_{b}")
            masks, zz = [], {}
            ok = True
            for group in groups_b:
                if (group, obs, b) not in zstore:
                    ok = False
                    break
                zg, zrg, _ = zstore[(group, obs, b)]
                zz[group] = zg
                masks.append(np.isfinite(zg) & np.isfinite(zrg))
            if not ok:
                continue
            m = np.logical_and.reduce(masks)
            zr0 = zstore[(groups_b[0], obs, b)][1]
            common[f"{obs}|{b}"] = {g: dict(n=int(m.sum()),
                                            mae=float(np.mean(np.abs(zz[g][m] - zr0[m]))))
                                    for g in groups_b}

    # ---------------- figures
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, b in zip(axes, BRANCHES):
        labels, vals, colors = [], [], []
        cmap = {"raw": "0.6", "out_dspace": "tab:green",
                "img_field_pnp": "tab:blue", "img_field_sl": "tab:orange"}
        for obs in ("model", "tracker"):
            for group in GROUPS:
                tag = f"{group}|{obs}|{b}"
                if tag not in results:
                    continue
                labels.append(f"{obs[:3]}\n{group.replace('img_field_', 'img_').replace('_dspace', '')}")
                vals.append(results[tag]["mae"])
                colors.append(cmap[group])
        bars = ax.bar(range(len(vals)), vals, color=colors)
        for bb_, v in zip(bars, vals):
            ax.text(bb_.get_x() + bb_.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", fontsize=7)
        ax.set_xticks(range(len(vals)), labels, fontsize=6)
        ax.set_title(f"E13 pointboard held-out Z MAE (branch {b})")
        ax.set_ylabel("mm")
    fig.tight_layout()
    fig.savefig(outdir / "e13_pb_mae_by_group.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, (obs, b) in zip(axes, (("model", "pnp"), ("tracker", "pnp"))):
        a = pf[(pf.group == "raw") & (pf.observer == obs) & (pf.branch == b)].set_index("fid")["mae"]
        cimg = pf[(pf.group == "img_field_pnp") & (pf.observer == obs)
                  & (pf.branch == b)].set_index("fid")["mae"]
        ax.scatter(a, cimg, s=22)
        lo = min(a.min(), cimg.min()) * 0.9
        hi = max(a.max(), cimg.max()) * 1.05
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.set_xlabel("raw per-sample MAE (mm)")
        ax.set_ylabel("img_field_pnp per-sample MAE (mm)")
        ax.set_title(f"{obs} (branch pnp), n={len(a)}")
    fig.tight_layout()
    fig.savefig(outdir / "e13_pb_sample_paired.png", dpi=130)
    plt.close(fig)

    summary = dict(
        method=("E13 pointboard independent-scene validation. Frozen full-data checkerboard "
                "packages (field + A/C per branch) applied to 36 never-fitted pointboard "
                "samples. Groups raw / out_dspace / img_field_{pnp,sl}; observers model / "
                "corr-shift tracker (tracker calibrated on tracked checkerboard corners, same "
                "observer calib and test). Reference: SL/mpdat z_proj at dot centers (single "
                "reference family). Sample = statistical unit (n=36); Wilcoxon on per-sample "
                "MAE; pointwise triple separate. Difference direction follows the comparison "
                "label literally at BOTH sample and point level: 'out - raw' = out minus raw, "
                "so negative err_diff_median = the group before the minus sign is better. "
                "Common-mask comparison included. Coverage and per-group scatter (view MAD) "
                "reported."),
        boundaries=("Single reference family (no PnP branch on the dot board); z_proj is a "
                    "projected SL/mpdat depth map, not an independent absolute certification. "
                    "Minimal-displacement 2D field is a candidate construction. Results bounded "
                    "to this optical state, protocol and reference; no extrapolation to other "
                    "sessions or natural scenes. Image-domain group includes sub-pixel bicubic "
                    "resampling effects that cannot be separated from displacement here."),
        reference_sanity_mae_mm=sanity,
        disparity_implementation_check=disp_check,
        tracker_anchor=track_anchor,
        fits=dict(tracker={f"{s}|{b}": v for (s, b), v in fits_tr.items()},
                  model_img={b: fits_m_img[b] for b in BRANCHES},
                  package_model={b: pkgs[b]["model"] for b in BRANCHES},
                  package_corner={b: pkgs[b]["corner"] for b in BRANCHES}),
        field_off_mean_views={b: off_mean[b].tolist() for b in BRANCHES},
        results=results,
        common_mask=common,
        coverage=coverage,
        compares=compares,
    )
    with open(outdir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
    print("wrote", outdir / "summary.json", flush=True)


def sample_compare_obs(group, b, pf):
    a = pf[(pf.group == group) & (pf.observer == "tracker") & (pf.branch == b)].set_index("fid")["mae"]
    bb = pf[(pf.group == group) & (pf.observer == "model") & (pf.branch == b)].set_index("fid")["mae"]
    d = (bb - a).dropna()
    if d.size < 5 or (d == 0).all():
        return dict(n=int(d.size))
    return dict(n=int(d.size), mean=float(d.mean()), median=float(d.median()),
                model_wins=int((d < 0).sum()),
                wilcoxon_p=float(scipy.stats.wilcoxon(d).pvalue))


def point_triple_obs(group, b, zstore):
    """label 'model - tracker' = model - tracker; negative err_diff = model better."""
    za, zr_a, _ = zstore[(group, "tracker", b)]
    zb, _, _ = zstore[(group, "model", b)]
    m = np.isfinite(za) & np.isfinite(zb) & np.isfinite(zr_a)
    dd = np.abs(zb[m] - zr_a[m]) - np.abs(za[m] - zr_a[m])
    return dict(n=int(m.sum()),
                err_diff_median=float(np.median(dd)),
                err_diff_abs_median=float(np.median(np.abs(dd))),
                pred_depth_absdiff_median=float(np.median(np.abs(za[m] - zb[m]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["track", "eval"], required=True)
    ap.add_argument("--out", default=str(E13 / "eval"))
    args = ap.parse_args()
    if args.stage == "track":
        run_tracking()
    else:
        run_eval(Path(args.out))


if __name__ == "__main__":
    main()
