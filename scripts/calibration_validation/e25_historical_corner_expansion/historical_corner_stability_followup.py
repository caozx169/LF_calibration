"""E25 diagnostic: distinguish per-view profile stability from mean-D field.

No fitting/retracking or detector selection. Reuses the frozen outer-fold raw
curve and references. Full (cell, view) correlations can be dominated by a
global angular profile that cancels when views are averaged for prediction.
"""
from __future__ import annotations

from configs.contracts import resolve_runtime_path

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import scripts.calibration_validation.common.historical_corner_expansion as H


def main():
    root = H.DEFAULT_OUT
    inv = json.loads((root / "inventory.json").read_text(encoding="utf-8"))
    tr = json.loads((root / "tracking_manifest.json").read_text(encoding="utf-8"))
    cols = np.flatnonzero(np.abs(H.OFFSETS).sum(1) > 0)
    results, records = {}, []
    for directory in sorted(root.iterdir()):
        if not (directory / "fits.json").is_file():
            continue
        ds = directory.name
        refs, folds, _ = H.get_references(ds)
        fits = json.loads((directory / "fits.json").read_text(encoding="utf-8"))
        frames = []
        for t in tr:
            if t["dataset"] != ds or "error" in t:
                continue
            key = t["key"]
            if key not in folds:
                candidate = [k for k in folds if Path(k).name == Path(key).name]
                if len(candidate) != 1:
                    continue
                key = candidate[0]
            with np.load(resolve_runtime_path(t["cache"])) as z:
                pts = z["tracked"].astype(float)
            D = H.disparity(pts)
            ok = np.isfinite(D[:, cols]).sum(1) >= math.ceil(len(cols)*.75)
            h, w = t["shape_hw"]
            f = dict(key=key, blocks=H.block_ids(np.nan_to_num(pts[:, :, H.CENTER]), w, h))
            fold = folds[key]
            for reference in ("pnp", "sl"):
                z = refs[(fold, key)][reference+"_z"].copy()
                if reference == "sl":
                    z[~refs[(fold, key)]["valid_mask"]] = np.nan
                z[~ok] = np.nan
                fit = fits[f"LK_cross13|{reference}|fold{fold}"]["raw"]
                f["resid_"+reference] = D-(fit["p"]*(1000/z[:, None])+fit["c"])
            frames.append(f)
        if not frames:
            continue
        frame_order = {Path(r["source_file"]).stem: i for i, r in enumerate(inv) if r["dataset"] == ds}
        frames.sort(key=lambda f: frame_order[Path(f["key"]).name])
        results[ds] = {}
        for reference in ("pnp", "sl"):
            ss = H.stable_field(frames, "resid_"+reference, cols)
            results[ds][reference] = ss
            records.append(dict(dataset=ds, reference=reference, n_frames=len(frames),
                                full_cell_view_r=ss["median_r"],
                                centered_cell_view_r=ss["after_per_view_global_profile_removed"]["median_r"],
                                meanD_spatial_r=ss["mean_disparity_spatial_field"]["median_r"],
                                meanD_spatial_q05=ss["mean_disparity_spatial_field"]["q05_r"],
                                n_valid_meanD_splits=ss["mean_disparity_spatial_field"]["n_valid_splits"],
                                median_common_spatial_cells=ss["mean_disparity_spatial_common_cells_median"]))
        print(ds, results[ds]["pnp"], flush=True)
    H.json_write(root / "stability_followup.json", results)
    pd.DataFrame(records).to_csv(root / "stability_followup.csv", index=False)


if __name__ == "__main__":
    main()
