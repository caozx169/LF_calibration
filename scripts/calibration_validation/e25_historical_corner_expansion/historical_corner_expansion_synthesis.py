"""Summarize E25 without rerunning image tracking or model/production work."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import scripts.calibration_validation.common.historical_corner_expansion as H


OLD = {
    "20251222": "20260930_corner_2x2_half_table",
    "20260526_2": "20261005_0526_2_corner_field",
    "20260526": "20261007_20260526_corner_field",
    "20260524": "20261007_20260524_corner_field",
    "20260319": "20261008_20260319_corner_field",
    "20250903": "20261008_20250903_corner_field",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=H.DEFAULT_OUT)
    args = ap.parse_args()
    root = args.root.resolve()
    inventory = json.loads((root / "inventory.json").read_text(encoding="utf-8"))
    tracks = json.loads((root / "tracking_manifest.json").read_text(encoding="utf-8"))
    table = H.combine(root)
    qualification = json.loads((H.ROOT / "docs/calibration/experiments/20260930_qualification_inventory/qualification_inventory.json").read_text(encoding="utf-8"))
    stratum = {r["id"]: r["stratum"] for r in qualification["items"]}
    depth = H.combine(root / "depth_holdout") if (root / "depth_holdout").is_dir() else pd.DataFrame()
    rows = []
    for ds, olddir in OLD.items():
        old = pd.read_csv(H.ROOT / 'runs/calibration' / olddir / "per_frame_metrics.csv")
        old.eval_ref = old.eval_ref.str.replace("eval_", "", regex=False)
        new = pd.read_csv(root / ds / "per_frame.csv")
        for tr in ("pnp", "sl"):
            for ev in ("pnp", "sl"):
                a = old[(old.train_ref == tr) & (old.eval_ref == ev)]
                b = new[(new.protocol == "LK_cross13") & (new.train_ref == tr) & (new.eval_ref == ev)]
                common_keys = sorted(set(a.key) & set(b.key))
                for oldstate, newstate in (("prefield", "raw"), ("dspace_infold", "field")):
                    aa = a[(a.state == oldstate) & a.key.isin(common_keys)].set_index("key")
                    bb = b[(b.state == newstate) & b.key.isin(common_keys)].set_index("key")
                    ix = sorted(set(aa.index) & set(bb.index))
                    delta = bb.loc[ix, "mae"] - aa.loc[ix, "mae"]
                    rows.append(dict(dataset=ds, train_ref=tr, eval_ref=ev, state=newstate,
                                     n_common_frames=len(ix), old_corner37_frame_equal_mae=float(aa.loc[ix, "mae"].mean()),
                                     new_LK13_frame_equal_mae=float(bb.loc[ix, "mae"].mean()),
                                     mean_new_minus_old=float(delta.mean()),
                                     median_abs_frame_mae_difference=float(delta.abs().median()),
                                     interpretation="Observer+angular subset+corner mask differ; descriptive, not isolated algorithm effect"))
    pd.DataFrame(rows).to_csv(root / "production37_comparison.csv", index=False)
    coverage = []
    for ds in dict.fromkeys(r["dataset"] for r in inventory):
        rs = [r for r in inventory if r["dataset"] == ds]
        ts = [t for t in tracks if t["dataset"] == ds]
        summary_path = root / ds / "summary.json"
        ss = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
        coverage.append(dict(dataset=ds, n_LF_poses=len(rs), n_81_stacks=sum(r["selected_file"] is not None for r in rs),
                             qualification_stratum=stratum.get(ds, "unknown"),
                             n_tracking=sum("error" not in t for t in ts), n_tracking_failures=sum("error" in t for t in ts),
                             n_ref_roster=ss.get("n_reference_roster"), n_scored_frames=ss.get("n_frames"),
                             status=ss.get("status", "no_angular_stack"),
                             nominal_scale_diagnostic=ds in H.EXCLUDED_SCALE,
                             center_identity_max_px=ss.get("center_identity_max_px"),
                             reason="" if ss.get("status") == "computed" else ss.get("reason", "No 81-page raw stack present in audited export paths")))
    pd.DataFrame(coverage).to_csv(root / "coverage.csv", index=False)
    if len(depth):
        keys = ["dataset", "protocol", "train_ref", "eval_ref"]
        select = keys + ["raw_frame_equal_mae", "field_frame_equal_mae", "field_mean_delta", "field_wilcoxon_p", "field_wins", "field_n"]
        paired = table[select].merge(depth[select], on=keys, suffixes=("_interleaved5", "_depth3"))
        paired.to_csv(root / "split_pressure_comparison.csv", index=False)
    qrows = []
    conditioning = []
    for p in sorted(root.glob("*/fits.json")):
        dataset_fits = json.loads(p.read_text(encoding="utf-8"))
        for tag, f in dataset_fits.items():
            q = f["quadratic"]
            qrows.append(dict(dataset=p.parent.name, fit=tag, monotone_train=q.get("quadratic_monotone_train"),
                              p=q["p"], q=q["q"], c=q["c"],
                              n_train_frames=f["n_train_frames"], field_max_abs=f["field_max_abs"]))
        source_rows = json.loads((H.BASE / p.parent.name / "extrinsic_verified/per_frame.json").read_text(encoding="utf-8"))
        source_rows = [r for r in source_rows if (r["kd_mode"], r["scheme"], r["mode"]) ==
                       ("train_radial2", "interleaved5", "pixel")]
        avec = [v["raw"]["p"]*1000 for tag, v in dataset_fits.items() if tag.startswith("LK_cross13|pnp|")]
        sensitivities = [r["mean_pnp_z_mm"]**2 / abs(dataset_fits[f"LK_cross13|pnp|fold{r['fold']}"]["raw"]["p"]*1000)
                         for r in source_rows]
        conditioning.append(dict(dataset=p.parent.name,
                                 median_raw_A_mm_px_per_viewstep=float(np.median(avec)), A_min=min(avec), A_max=max(avec),
                                 median_frame_zbar_mm=float(np.median([r["mean_pnp_z_mm"] for r in source_rows])),
                                 median_frame_zbar_squared_over_absA_mm_per_disparity_px_per_step=float(np.median(sensitivities)),
                                 boundary="Frame-mean Z approximation; conditioning diagnostic, not a physical noise budget"))
    pd.DataFrame(qrows).to_csv(root / "curve_identifiability.csv", index=False)
    pd.DataFrame(conditioning).to_csv(root / "geometry_conditioning.csv", index=False)
    tc = pd.DataFrame(tracks)
    tc.to_csv(root / "tracking_qc.csv", index=False)
    main = table[(table.protocol == "LK_cross13") & (table.train_ref == "pnp") & (table.eval_ref == "pnp") & ~table.nominal_scale_diagnostic]
    total = dict(n_observation_datasets=len(coverage), n_LF_poses=len(inventory),
                 n_81_stack_poses=sum(r["selected_file"] is not None for r in inventory),
                 n_computed_datasets=int(sum(c["status"] == "computed" for c in coverage)),
                 n_ordinary_computed_datasets=len(main),
                 n_ordinary_scored_frames=int(main.n_frames.sum()),
                 n_all_computed_scored_frames=int(sum(c["n_scored_frames"] or 0 for c in coverage)),
                 n_ordinary_nominal_field_benefit_p_lt_05=int(((main.field_mean_delta < 0) & (main.field_wilcoxon_p < .05)).sum()),
                 n_ordinary_nominal_field_harm_p_lt_05=int(((main.field_mean_delta > 0) & (main.field_wilcoxon_p < .05)).sum()),
                 n_ordinary_no_detected_field_difference=int((main.field_wilcoxon_p >= .05).sum()),
                 n_tracking_failure_records=int(tc.get("error", pd.Series(dtype=str)).notna().sum()),
                 reference_warning="PnP and SL are references, not independent absolute ground truth",
                 validation_warning="Interleaved and depth3 change both fitting coverage and the reference K/D/T; no single-component attribution")
    total["ordinary_means"] = "Non-gross-nominal-conflict main table; includes conditional batches, not 17 comparable or independent hardware families"
    H.json_write(root / "synthesis.json", total)
    print(json.dumps(total, indent=2))


if __name__ == "__main__":
    main()
