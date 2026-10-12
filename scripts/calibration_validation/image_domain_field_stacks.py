# -*- coding: utf-8 -*-
"""E12 (task B): build in-fold image-domain 2D field assets for the V6 warp experiment.

Construction (candidate, NOT identified optics): the corner in-fold D-space correction
(fit_trainfold_field, same as E11) gives a scalar disparity offset off[bx,by,v] per
(block, view37). A scalar D offset does not uniquely determine a 2D per-view pixel
shift; we use the MINIMAL-DISPLACEMENT construction along the view-offset direction:
    s_v(p) = -off[bx(p),by(p),v] * (dy:dv, dx:du)_v      [pixels]
because the corner disparity is D_v = ((p_v - p_c) . (du,dv)) / |offset|^2, so moving
view-v content by s changes D_v by (s . (du,dv))/|offset|^2; s = -off*(du,dv) is the
minimal-norm solution achieving D_corr = D - off.
fieldoffset component order "xy": comp0 = x-shift = -off*du, comp1 = y-shift = -off*dv.
Center view (0,0) keeps zero shift by construction (its off column is 0).

Warp semantics follow pipelines/run_apply_fieldoffset.py exactly (production impl.):
  shifts upsampled (4,3)->(H,W) bilinear align_corners=False after axis permute,
  corrected(y,x) = input(y - shift_y, x - shift_x) via grid_sample bicubic/border,
  align_corners=True; uint8 -> [0,1] float -> warp -> round back to uint8.
Views are selected by V6's actual 9-view cross [[-2,0]..[2,0]] (config_base viewspos),
all inside the 37-view corner set, so every model view has a correction basis; the
field arrays still carry all 37 views (uncovered 44 pages are written through
unchanged), matching the production "uncalibrated views kept" behavior.

Branches: pnp-fitted field and sl-fitted field are recorded separately (never mixed);
plus an all-zero field group that passes the identical read/warp/write path
(identity-resampling control).

Writes tmp/calibration/20261004_image_domain_field/{fields.npz, manifest.json}.
The actual warping runs on A1003 (stacks already there); see remote script
warp_stacks_remote.py emitted next to the assets.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.optimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corner_2x2_half_table import (  # noqa: E402
    CENTER_LOCAL, EXPECTED_MAE, FIELD_CAL, MODELS, OBS, SL_DIR, VIEW_IDX,
    corner_disparity, fit_trainfold_field, load_observer, load_references,
)

OUT = Path("tmp/calibration/20261004_image_domain_field")
PILOT_FRAMES = ["00005", "00018", "00046"]  # near / sign-flip / far depth samples
# V6's 9-view cross (config_base.yaml viewspos), [v,u] with v = image-row offset
MODEL_VIEWS9 = [[-2, 0], [-1, 0], [0, -2], [0, -1], [0, 0], [0, 1], [0, 2], [1, 0], [2, 0]]
# 81-page stack order used by the E10 eval config (row-major, first coord = v, -4..4)
SOURCE81 = [[v, u] for v in range(-4, 5) for u in range(-4, 5)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    refs5, fold_of, sanity = load_references(MODELS, OBS, SL_DIR)
    print(f"reference sanity: {sanity:.3f} mm (expect ~{EXPECTED_MAE})", flush=True)
    keys43, boards, uv_offsets, disp_check = load_observer(FIELD_CAL)
    print(f"observer: 43 boards, disp check {disp_check:.2e}", flush=True)

    frames = []
    for bi, key in enumerate(keys43):
        fold = fold_of[key]
        ref = refs5[(fold, key)]
        pts = boards[bi]
        cost = np.linalg.norm(pts[:, None, :, CENTER_LOCAL] - ref["xy"][None, :, :], axis=2)
        cost[~np.isfinite(cost)] = 1e6
        rows, cols = scipy.optimize.linear_sum_assignment(cost)
        frames.append(dict(key=key, fold=fold, pts=pts, perm=cols[np.argsort(rows)]))
    for f in frames:
        f["D_prefield"] = corner_disparity(f["pts"], uv_offsets)
        f["xy_center"] = f["pts"][:, :, CENTER_LOCAL]

    def ref_of(f, fold, col):
        return refs5[(fold, f["key"])][col][f["perm"]]

    # ---------------- in-fold corner dspace fits (same code path as E11)
    fits = {}
    for rname, rcol in (("pnp", "pnp_z"), ("sl", "sl_z")):
        for fold in range(5):
            train = [f for f in frames if fold_of[f["key"]] != fold]
            D_tr = np.concatenate([f["D_prefield"] for f in train])
            z_tr = np.concatenate([ref_of(f, fold, rcol) for f in train])
            xy_tr = np.concatenate([f["xy_center"] for f in train])
            ok = np.isfinite(z_tr)
            if rname == "sl":
                ok &= np.concatenate([ref_of(f, fold, "valid_mask") for f in train])
            off, a, c, n, rms = fit_trainfold_field(D_tr[ok], z_tr[ok], xy_tr[ok])
            fits[(rname, fold)] = dict(offset=off, a=a, c=c, n=n, rms=rms)
        print(f"fits done: {rname}", flush=True)

    # ---------------- build 2D field arrays F[rname][fold] = (4,3,37,2), xy component order
    F = {}
    for rname in ("pnp", "sl"):
        F[rname] = np.zeros((5, 4, 3, 37, 2))
        for fold in range(5):
            off = fits[(rname, fold)]["offset"]  # (4,3,37) D units
            for v in range(37):
                dv, du = uv_offsets[v]
                F[rname][fold, :, :, v, 0] = -off[:, :, v] * du  # x-shift
                F[rname][fold, :, :, v, 1] = -off[:, :, v] * dv  # y-shift

    # ---------------- coverage assertions
    uv_list = [list(map(float, row)) for row in uv_offsets]  # [dv, du] == [v, u]
    for mv in MODEL_VIEWS9:
        assert mv in uv_list, f"model view {mv} has no corner-correction basis"
    assert [18] == [i for i, p in enumerate(uv_list) if p == [0.0, 0.0]]
    model_pages = [SOURCE81.index(mv) for mv in MODEL_VIEWS9]
    print("model views -> stack pages:", model_pages, flush=True)

    # ---------------- pilot corner payload (detected per-view positions, MATLAB 1-based)
    pilot = {}
    for f in frames:
        fid = f["key"].split("/")[1]
        if fid in PILOT_FRAMES:
            pilot[fid] = dict(pts_vu=f["pts"].tolist())  # (88,2,37) as (x,y) per view

    # ---------------- manifest
    fold_of44 = {k.split("/")[1]: int(v) for k, v in fold_of.items()}
    assert len(fold_of44) == 44
    manifest = dict(
        dataset="20251222",
        stack_dir_remote="/home/disk2/realdata/20251222_checkerboard44/checkerboard",
        frames=[f"{i:05d}" for i in (2, 3, *range(5, 47))],
        fold_of=fold_of44,
        groups=["zero", "field_pnp", "field_sl"],
        source81=SOURCE81,
        model_views9=MODEL_VIEWS9,
        model_pages0=model_pages,
        uv_offsets_vu=uv_list,
        block_meta=dict(block_size=256, image_hw=[768, 1024], n_blocks_x=4, n_blocks_y=3,
                        axis_order="xy", uv_order="vu", offset_component_order="xy"),
        warp_semantics=("production apply_fieldoffsets: shifts upsampled (4,3)->(H,W) bilinear "
                        "align_corners=False after permute(1,0); corrected(y,x) = "
                        "input(y - shift_y, x - shift_x), grid_sample bicubic/border, "
                        "align_corners=True; uint8 roundtrip"),
        field_construction=("candidate minimal-displacement construction from the corner in-fold "
                            "D-space block-median correction: shift_v = -off[v] * (du,dv)_v; "
                            "NOT an identified optical distortion; D-space scalar cannot uniquely "
                            "determine a 2D per-view displacement"),
        fits={f"{rname}|fold{fold}": dict(a=fits[(rname, fold)]["a"], c=fits[(rname, fold)]["c"],
                                          n=fits[(rname, fold)]["n"],
                                          train_robust_rms=fits[(rname, fold)]["rms"])
              for rname in ("pnp", "sl") for fold in range(5)},
        pilot_frames=PILOT_FRAMES,
        pilot_corners=pilot,
        reference_sanity_mae_mm=sanity,
        disparity_check_max_abs_diff=disp_check,
    )
    np.savez_compressed(OUT / "fields.npz",
                        F_pnp=F["pnp"].astype(np.float64),
                        F_sl=F["sl"].astype(np.float64),
                        F_zero=np.zeros_like(F["pnp"]))
    with open(OUT / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
    print("wrote", OUT / "fields.npz", "and manifest.json", flush=True)
    for rname in ("pnp", "sl"):
        mags = [float(np.abs(F[rname][fold]).max()) for fold in range(5)]
        print(f"{rname} field |shift| max per fold: {[round(m, 4) for m in mags]} px", flush=True)


if __name__ == "__main__":
    main()
