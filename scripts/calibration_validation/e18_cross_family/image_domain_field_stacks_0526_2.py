# -*- coding: utf-8 -*-
"""E18 work-3 stage B: in-fold image-domain 2D field assets for dataset 20260526_2.

Same construction as E12 (image_domain_field_stacks.py), corner-observer only:
the corner in-fold D-space correction (fit_trainfold_field, same code path as the
0526_2 stage-A script corner_correction_0526_2.py) gives off[bx,by,v] per
(block, view37); the MINIMAL-DISPLACEMENT candidate turns the scalar D offset into
a 2D per-view pixel shift s_v = -off[v] * (du,dv)_v (NOT an identified optical
distortion; a D-space scalar cannot uniquely determine a 2D displacement).

Families differences vs 1222: 25 roster frames (7 mat boards without SL references
dropped), depth gate [650,1450] mm, stacks at D:/BBNC/Dataset/20260526_2/checker_remap.

Writes tmp/calibration/20261005_0526_2_image_field/{fields.npz, manifest.json}.
The warp runs locally (CUDA) via warp_stacks_0526_2.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.optimize

import scripts.calibration_validation.common.corner_2x2_half_table as C  # noqa: E402
from scripts.calibration_validation.common.corner_correction_0526_2 import (  # noqa: E402
    DATASET, DEPTH_GATE, EXPECTED_MAE, FIELD_CAL, MODELS, OBS, SL_DIR,
    load_observer_family,
)

OUT = Path('runs/calibration/20261005_0526_2_image_field')
# 81-page stack order (row-major, first coord = v, -4..4); same layout as 1222
SOURCE81 = [[v, u] for v in range(-4, 5) for u in range(-4, 5)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    C.DATASET = DATASET
    C.DEPTH_GATE = DEPTH_GATE

    refs5, fold_of, sanity = C.load_references(MODELS, OBS, SL_DIR)
    print(f"reference sanity: {sanity:.3f} mm (expect ~{EXPECTED_MAE})", flush=True)
    keys_all, boards, uv_offsets, disp_check = load_observer_family(FIELD_CAL)
    print(f"observer: {len(keys_all)} boards, disp check {disp_check:.2e}", flush=True)

    frames = []
    dropped = []
    for bi, key in enumerate(keys_all):
        if key not in fold_of:
            dropped.append(key)
            continue
        fold = fold_of[key]
        ref = refs5[(fold, key)]
        pts = boards[bi]
        cost = np.linalg.norm(pts[:, None, :, C.CENTER_LOCAL] - ref["xy"][None, :, :], axis=2)
        cost[~np.isfinite(cost)] = 1e6
        rows, cols = scipy.optimize.linear_sum_assignment(cost)
        frames.append(dict(key=key, fold=fold, pts=pts, perm=cols[np.argsort(rows)],
                           mean_sl_z=float(np.nanmean(ref["sl_z"]))))
    print(f"paired frames: {len(frames)}/{len(keys_all)} (dropped "
          f"{[d.split('/')[-1] for d in dropped]})", flush=True)
    assert not dropped == [] and len(frames) == 25

    for f in frames:
        f["D_prefield"] = C.corner_disparity(f["pts"], uv_offsets)
        f["xy_center"] = f["pts"][:, :, C.CENTER_LOCAL]

    def ref_of(f, fold, col):
        return refs5[(fold, f["key"])][col][f["perm"]]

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
            off, a, c, n, rms = C.fit_trainfold_field(D_tr[ok], z_tr[ok], xy_tr[ok])
            fits[(rname, fold)] = dict(offset=off, a=a, c=c, n=n, rms=rms)
        print(f"fits done: {rname}", flush=True)

    # F[rname][fold] = (4,3,37,2), xy component order; center view keeps zero shift
    F = {}
    for rname in ("pnp", "sl"):
        F[rname] = np.zeros((5, 4, 3, 37, 2))
        for fold in range(5):
            off = fits[(rname, fold)]["offset"]
            for v in range(37):
                dv, du = uv_offsets[v]
                F[rname][fold, :, :, v, 0] = -off[:, :, v] * du
                F[rname][fold, :, :, v, 1] = -off[:, :, v] * dv

    uv_list = [list(map(float, row)) for row in uv_offsets]
    assert [C.CENTER_LOCAL] == [i for i, p in enumerate(uv_list) if p == [0.0, 0.0]]
    pages37 = [(int(dv) + 4) * 9 + (int(du) + 4) + 1 for dv, du in uv_list]  # MATLAB 1-based

    # pilot frames: nearest / median / farthest by mean SL depth
    order = sorted(frames, key=lambda f: f["mean_sl_z"])
    pilot_frames = [order[0]["key"].split("/")[1],
                    order[len(order) // 2]["key"].split("/")[1],
                    order[-1]["key"].split("/")[1]]
    pilot = {}
    for f in frames:
        fid = f["key"].split("/")[1]
        if fid in pilot_frames:
            pilot[fid] = dict(pts_vu=f["pts"].tolist())

    fold_of_fid = {k.split("/")[1]: int(v) for k, v in fold_of.items()}
    manifest = dict(
        dataset=DATASET,
        stack_dir_local="D:/BBNC/Dataset/20260526_2/checker_remap",
        frames=sorted(fold_of_fid),
        fold_of=fold_of_fid,
        groups=["zero", "field_pnp", "field_sl"],
        source81=SOURCE81,
        uv_offsets_vu=uv_list,
        pages37_1based=pages37,
        center_local_0based=C.CENTER_LOCAL,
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
                                          train_robust_rms=fits[(rname, fold)]["rms"],
                                          offset_abs_max=float(np.abs(fits[(rname, fold)]["offset"]).max()))
              for rname in ("pnp", "sl") for fold in range(5)},
        pilot_frames=pilot_frames,
        pilot_corners=pilot,
        dropped_boards=[d.split("/")[-1] for d in dropped],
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
    print("pilot frames (near/mid/far):", pilot_frames, flush=True)


if __name__ == "__main__":
    main()
