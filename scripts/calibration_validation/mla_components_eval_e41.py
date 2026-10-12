"""Reuse E40's verified RAW observer/evaluator with E41 grids and solver."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import cv2
from threadpoolctl import threadpool_limits

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mla_refine_eval_e40 as engine
from algorithms.robust_linear import fast_robust_linear

ROOT = REPO / "tmp/calibration/20261010_mla_components_e41"


def intrinsic_provenance(root, datasets):
    """Label the reused evaluator's E41 outputs without changing any scores."""
    out = Path(root) / "eval/intrinsic"
    observer = "E41 six frozen grid combinations: encoded uint8 cornerSubPix; stored_public is a separate historical MAT diagnostic"
    scope = "E41 reuses E40's train-only radial2 K/rigid T and E39 native SL identities; six candidates plus stored_public, 142 K frames/130 independent SL frames"
    for dataset in datasets:
        path = out / dataset / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        summary["observer_domains"] = observer
        summary["primary_scope"] = scope
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    path = out / "validation.json"
    validation = json.loads(path.read_text(encoding="utf-8"))
    validation["observer_domain"] = observer
    path.write_text(json.dumps(validation, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    path = out / "study_summary.json"
    study = json.loads(path.read_text(encoding="utf-8"))
    for summary in study["summaries"]:
        summary["observer_domains"] = observer
        summary["primary_scope"] = scope
    path.write_text(json.dumps(study, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("inspect", "anchors", "extract", "evaluate", "intrinsic"), required=True)
    parser.add_argument("--candidate-manifest", type=Path, default=ROOT / "candidate_manifest.json")
    parser.add_argument("--datasets", nargs="+", default=list(engine.DATASETS))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--keys", nargs="+")
    parser.add_argument("--set-types", nargs="+", choices=("checker", "real"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(4)
    threadpool_limits(1)
    engine.fast_robust_linear = fast_robust_linear
    specs = engine.candidate_specs(args.candidate_manifest, args.datasets)
    getattr(engine, args.phase)(args, specs)
    if args.phase == "intrinsic":
        intrinsic_provenance(args.root, args.datasets)


if __name__ == "__main__":
    main()
