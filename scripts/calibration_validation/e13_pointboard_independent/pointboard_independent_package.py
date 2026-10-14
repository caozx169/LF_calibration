# -*- coding: utf-8 -*-
"""E13: freeze candidate calibration packages on ALL 43 checkerboard frames (20251222).

The pointboard scene (36 samples with SL/mpdat z_proj, never touched by E09-E12 fits)
is the independent test scene. Per user's protocol: candidate packages are determined
by the checkerboard ONLY, then frozen and applied to pointboard without refitting.

Each frame contributes its OWN-fold reference values (the same numbers under which it
appears in the E09-E12 held-out tables); the package therefore averages over the five
fold K/D/T draws instead of picking one fold's chain.

Per reference branch b in {pnp, sl}, fitted on all 43 frames:
  * spatial field off_b (4,3,37) D-space block-median (fit_trainfold_field, E11 code
    path) + corner curve (a,c) refit on corrected corner D  [= fit_trainfold_field
    outputs];
  * output-domain model correction: off_mean_b (4,3) = mean over the 36 non-center
    views (E11 view-mean aggregation), model curve refit on corrected model D
    (A2-style: corner field kept, model A/C refit -- E11 showed this reaches the
    "own" level);
  * raw-state curves (corner / model) for the raw control group.

Also emits the image-domain 2D shift fields F_b (4,3,37,2) via the SAME
minimal-displacement candidate construction as E12 (shift_v = -off_b[v]*(du,dv)_v,
center view zero) plus a manifest for the local warp driver. F_b carries a single
"fold" slot (full-data fit).

Reads source assets + E10 raw model npz cache; writes only to
tmp/calibration/20261004_pointboard_independent/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.optimize

from scripts.calibration_validation.common.corner_2x2_half_table import (  # noqa: E402
    CENTER_LOCAL, EXPECTED_MAE, FIELD_CAL, MODELS, OBS, SL_DIR, VIEW_IDX,
    block_ids, corner_disparity, fit_curve, fit_trainfold_field, load_observer,
    load_references,
)
from scripts.calibration_validation.common.model_2x2_column import load_model_disp, sample_model_D  # noqa: E402
from scripts.calibration_validation.common.image_domain_field_eval import MIN_VIEWS_CORNER  # noqa: E402
from scripts.calibration_validation.common.image_domain_field_strict_eval import NPZ_RAW  # noqa: E402
from scripts.calibration_validation.common.image_domain_field_stacks import MODEL_VIEWS9, SOURCE81  # noqa: E402

OUT = Path('runs/calibration/20261004_pointboard_independent')
PB_FRAMES = [f"{i:05d}" for i in range(2, 39) if i != 33]  # 36 samples with z_proj


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    refs5, fold_of, sanity = load_references(MODELS, OBS, SL_DIR)
    print(f"reference sanity: {sanity:.3f} mm (expect ~{EXPECTED_MAE})", flush=True)
    keys43, boards, uv_offsets, disp_check = load_observer(FIELD_CAL)
    print(f"observer: 43 boards, disp anchor {disp_check:.2e}", flush=True)
    disp_raw = load_model_disp(NPZ_RAW)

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
        f["D_corner"] = corner_disparity(f["pts"], uv_offsets)
        f["xy_center"] = f["pts"][:, :, CENTER_LOCAL]
        f["D_model"] = sample_model_D(disp_raw[f["key"].split("/")[1]], f["xy_center"])
    md_max = 0.0
    for f in frames:
        ref = refs5[(f["fold"], f["key"])]
        dm = np.linalg.norm(f["pts"][:, :, CENTER_LOCAL] - ref["xy"][f["perm"]], axis=1)
        md_max = max(md_max, float(np.nanmax(dm)))
    print(f"corner correspondence max match: {md_max:.3f} px", flush=True)

    def ref_own(f, col):
        """Each frame's own-fold reference (E09-E12 held-out table values)."""
        return refs5[(f["fold"], f["key"])][col][f["perm"]]

    def mask_own(f):
        return refs5[(f["fold"], f["key"])]["valid_mask"][f["perm"]]

    pkg = {}
    F = {}
    for rname, rcol in (("pnp", "pnp_z"), ("sl", "sl_z")):
        D_cb = np.concatenate([f["D_corner"] for f in frames])          # (N,37)
        z = np.concatenate([ref_own(f, rcol) for f in frames])
        xy = np.concatenate([f["xy_center"] for f in frames])
        D_m = np.concatenate([f["D_model"] for f in frames])            # (N,)
        ok = np.isfinite(z)
        if rname == "sl":
            ok &= np.concatenate([mask_own(f) for f in frames])

        # corner spatial field + corrected corner curve (E11 code path)
        off, a_cb, c_cb, n_fit, rms_fit = fit_trainfold_field(D_cb[ok], z[ok], xy[ok])
        off_mean = np.nanmean(off[:, :, VIEW_IDX], axis=2)              # (4,3) D units

        # model curves: raw + output-domain-corrected (A2-style)
        bx, by = block_ids(xy)
        D_m_corr = D_m - off_mean[bx, by]
        a_m_raw, c_m_raw, n_mraw, rms_mraw = fit_curve(z[ok], D_m[ok])
        a_m_out, c_m_out, n_mout, rms_mout = fit_curve(z[ok], D_m_corr[ok])

        # corner raw curve (view-mean aggregation, MIN_VIEWS_CORNER gate)
        Dv = D_cb[:, VIEW_IDX]
        nv = np.isfinite(Dv).sum(1)
        Dm_cb = np.where(nv >= MIN_VIEWS_CORNER, np.nanmean(Dv, axis=1), np.nan)
        a_cb_raw, c_cb_raw, n_cbraw, rms_cbraw = fit_curve(z[ok], Dm_cb[ok])

        pkg[rname] = dict(
            field_off=off.tolist(), field_off_mean_views=off_mean.tolist(),
            corner=dict(a_corrected=a_cb, c_corrected=c_cb, n=n_fit, rms=rms_fit,
                        a_raw=a_cb_raw, c_raw=c_cb_raw, n_raw=n_cbraw, rms_raw=rms_cbraw),
            model=dict(a_raw=a_m_raw, c_raw=c_m_raw, n_raw=n_mraw, rms_raw=rms_mraw,
                       a_outcorrected=a_m_out, c_outcorrected=c_m_out,
                       n_out=n_mout, rms_out=rms_mout),
        )
        Fb = np.zeros((1, 4, 3, 37, 2))
        for v in range(37):
            dv, du = uv_offsets[v]
            Fb[0, :, :, v, 0] = -off[:, :, v] * du
            Fb[0, :, :, v, 1] = -off[:, :, v] * dv
        F[rname] = Fb
        print(f"{rname}: field |shift| max {float(np.abs(Fb).max()):.4f} px, "
              f"corner a/c corrected {a_cb:.4f}/{c_cb:.4f}, "
              f"model a/c raw {a_m_raw:.4f}/{c_m_raw:.4f} out {a_m_out:.4f}/{c_m_out:.4f}",
              flush=True)

    # coverage assertion: model 9-view cross inside the 37-view corner set
    uv_list = [list(map(float, row)) for row in uv_offsets]
    for mv in MODEL_VIEWS9:
        assert mv in uv_list, f"model view {mv} has no correction basis"
    model_pages = [SOURCE81.index(mv) for mv in MODEL_VIEWS9]

    (OUT / "package_pnp.json").write_text(
        json.dumps(pkg["pnp"], ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "package_sl.json").write_text(
        json.dumps(pkg["sl"], ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(OUT / "e13_fields.npz", F_pnp=F["pnp"], F_sl=F["sl"])

    manifest = dict(
        experiment="E13 pointboard independent-scene validation (frozen checkerboard packages)",
        dataset="20251222",
        field_fit="all 43 checkerboard frames, each frame's own-fold references",
        cb_frames=[k.split("/")[1] for k in keys43],
        pb_frames=PB_FRAMES,
        fold_of={fid: 0 for fid in [k.split("/")[1] for k in keys43] + PB_FRAMES},
        groups=["field_pnp", "field_sl"],
        source81=SOURCE81,
        model_views9=MODEL_VIEWS9,
        model_pages0=model_pages,
        uv_offsets_vu=uv_list,
        block_meta=dict(block_size=256, image_hw=[768, 1024], n_blocks_x=4, n_blocks_y=3,
                        axis_order="xy", uv_order="vu", offset_component_order="xy"),
        warp_semantics="same as E12 (production apply_fieldoffsets; see warp_stacks_remote.py)",
        field_construction=("minimal-displacement candidate from the full-data corner D-space "
                            "block-median correction: shift_v = -off[v]*(du,dv)_v; center view "
                            "zero; NOT an identified optical distortion"),
        reference_sanity_mae_mm=sanity,
        disparity_check_max_abs_diff=disp_check,
        corner_match_max_px=md_max,
    )
    (OUT / "manifest_e13.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote package_{pnp,sl}.json, e13_fields.npz, manifest_e13.json", flush=True)


if __name__ == "__main__":
    main()
