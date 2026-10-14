"""E25 depth-group holdout using E25 frozen cached image tracks, no new images.

Every fold uses the archived depth3 train-only K/D/T and refits A/C and spatial
field on that fold's training frames. This deliberately changes the reference
chain too: it is a whole-chain coverage stress test, not an observer-only cause
attribution. It never picks detector parameters from reference errors.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import scripts.calibration_validation.common.historical_corner_expansion as H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=H.DEFAULT_OUT)
    ap.add_argument("--datasets", nargs="*")
    args = ap.parse_args()
    os.chdir(H.ROOT)
    source = args.source.resolve()
    out = source / "depth_holdout"
    out.mkdir(parents=True, exist_ok=True)
    inventory = json.loads((source / "inventory.json").read_text(encoding="utf-8"))
    tracking = json.loads((source / "tracking_manifest.json").read_text(encoding="utf-8"))
    H.REFERENCE_SCHEME = "depth3"
    datasets = sorted({r["dataset"] for r in inventory if r["selected_file"] and r["kd_status"] == "train_radial2"})
    for ds in datasets:
        if args.datasets and ds not in args.datasets:
            continue
        print(f"depth holdout {ds}", flush=True)
        try:
            H.evaluate_dataset(ds, [r for r in inventory if r["dataset"] == ds], tracking, out)
        except Exception as e:
            import traceback
            traceback.print_exc()
            d = out / ds; d.mkdir(parents=True, exist_ok=True)
            H.json_write(d / "summary.json", dict(dataset=ds, status="evaluation_failed", error=f"{type(e).__name__}: {e}"))
    H.combine(out)


if __name__ == "__main__":
    main()
