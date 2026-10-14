"""Reproduce E25 algebra, synthetic-image and archived-reference anchors."""
from __future__ import annotations

from configs.contracts import resolve_runtime_path

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import scipy
import tifffile

import scripts.calibration_validation.common.historical_corner_expansion as H


def main():
    root = H.DEFAULT_OUT
    z = np.linspace(700, 2400, 180)
    d = (-2.4 * 1000/z + 3.1)[:, None] * np.ones((1, 12))
    linear = H.fit_curve(z, d)
    zz = H.invert(d.mean(1), linear)
    dq = -2.4*1000/z + .16*(1000/z)**2 + 3.1
    quadratic = H.fit_curve(z, dq[:, None]*np.ones((1, 12)), True)
    zq = H.invert(dq, quadratic)
    pts = np.full((4, 2, len(H.OFFSETS)), 100.)
    for j, (dv, du) in enumerate(H.OFFSETS):
        pts[:, 0, j] += 1.7*du
        pts[:, 1, j] += 1.7*dv
    D = H.disparity(pts)
    algebra = dict(linear_roundtrip_max_mm=float(np.max(np.abs(zz-z))),
                   quadratic_roundtrip_max_mm=float(np.max(np.abs(zq-z))),
                   disparity_known_1_7_max_diff=float(np.nanmax(abs(D-1.7))),
                   center_is_nan=bool(np.isnan(D[:, H.CENTER]).all()),
                   protocol_pages=H.PAGES.tolist())
    H.json_write(root / "verification_synthetic.json", algebra)
    n = 256
    r, c = np.indices((n, n))
    center = (((r//32+c//32) % 2)*180+40).astype(np.uint8)
    center = cv2.GaussianBlur(center, (0, 0), .8)
    pts = np.array([[x+1, y+1] for y in range(32, 225, 32) for x in range(32, 225, 32)], float)
    synthetic = []
    for slope in (-1.5, -.4, 0., .4, 1.5):
        stack = []
        for v in range(9):
            for u in range(9):
                matrix = np.array([[1, 0, (u-4)*slope], [0, 1, (v-4)*slope]], np.float32)
                stack.append(cv2.warpAffine(center, matrix, (n, n), flags=cv2.INTER_CUBIC,
                                            borderMode=cv2.BORDER_REFLECT))
        path = root / f"synthetic_known_shift_{slope:+.2f}.tif"
        tifffile.imwrite(path, np.array(stack), photometric="minisblack")
        row = dict(dataset="synthetic", key=str(slope), source_file=str(path), selected_file=str(path),
                   selected_info=H.inspect_tiff(path), seed_xy=pts.tolist(), seed_valid=[True]*len(pts))
        tracked = H.track_one(row, root)
        with np.load(resolve_runtime_path(tracked["cache"])) as cache:
            observed = H.disparity(cache["tracked"].astype(float))
        synthetic.append(dict(expected_px_per_step=slope, median=float(np.nanmedian(observed)),
                              p95_abs_error=float(np.nanpercentile(np.abs(observed-slope), 95)),
                              wrong_sign_count=int(np.sum(observed*slope < 0)),
                              track_fraction=tracked["track_fraction"]))
    H.json_write(root / "verification_lk_synthetic.json", synthetic)
    archived = {r["dataset"]: r for r in json.loads((H.ROOT / "docs/calibration/experiments/20260930_all_sl_datasets/extrinsic_summary.json").read_text(encoding="utf-8"))}
    comparison, row_count, pair_mismatches = [], 0, 0
    for path in root.glob("*/summary.json"):
        s = json.loads(path.read_text(encoding="utf-8"))
        if s.get("status") != "computed":
            continue
        wanted = archived[s["dataset"]]["pixel"]["z_mae_frame_equal_mm"]
        comparison.append(dict(dataset=s["dataset"], computed=s["reference_sanity_mae_mm"], published=wanted,
                               abs_diff=abs(s["reference_sanity_mae_mm"]-wanted)))
        table = pd.read_csv(path.parent / "per_frame.csv")
        row_count += len(table)
        selected = table[table.state.isin(["raw", "field"])]
        counts = selected.pivot(index=["key", "protocol", "train_ref", "eval_ref"], columns="state", values="n_common")
        pair_mismatches += int((counts.raw != counts.field).sum())
    stability = json.loads((root / "stability_followup.json").read_text(encoding="utf-8"))
    full_r_diff = []
    for ds, references in stability.items():
        s = json.loads((root / ds / "summary.json").read_text(encoding="utf-8"))
        for reference in ("pnp", "sl"):
            full_r_diff.append(abs(references[reference]["median_r"] - s["static_field_stability"]["LK_cross13|"+reference]["median_r"]))
    tracks = json.loads((root / "tracking_manifest.json").read_text(encoding="utf-8"))
    correlations = [t["raw_vs_audited_source_center_correlation"] for t in tracks
                    if t.get("raw_vs_audited_source_center_correlation") is not None]
    anchors = dict(reference_sanity_max_diff_mm=max(r["abs_diff"] for r in comparison),
                   n_reference_sanity_checked=len(comparison), stability_followup_full_r_anchor_max_diff=max(full_r_diff),
                   tracking_records=len(tracks), tracking_failures=sum("error" in t for t in tracks),
                   raw_vs_audited_source_center_corr_min=min(correlations),
                   center_identity_max_px=max(json.loads(p.read_text(encoding="utf-8")).get("center_identity_max_px", 0) for p in root.glob("*/summary.json")),
                   per_frame_primary_rows=row_count, raw_field_paired_count_mismatches=pair_mismatches,
                   numpy=np.__version__, opencv=cv2.__version__, scipy=scipy.__version__, tifffile=tifffile.__version__)
    pd.DataFrame(comparison).to_csv(root / "reference_sanity_anchors.csv", index=False)
    H.json_write(root / "verification_anchors.json", anchors)
    assert anchors["reference_sanity_max_diff_mm"] == 0
    assert anchors["stability_followup_full_r_anchor_max_diff"] == 0
    assert pair_mismatches == 0
    assert algebra["disparity_known_1_7_max_diff"] < 1e-12
    assert max(x["wrong_sign_count"] for x in synthetic) == 0
    print(json.dumps(anchors, indent=2))
    print(json.dumps(synthetic, indent=2))


if __name__ == "__main__":
    main()
