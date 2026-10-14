"""Read-only E44 arithmetic/identity QA using the existing independent checker."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO=Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO/"tmp/calibration/20261010_mla_components_e41/validation"))
from scripts.calibration_validation.common import mla_refine_eval_e40
sys.modules.setdefault("mla_refine_eval_e40", mla_refine_eval_e40)
from independent_validation_e41 import previous,paired_statistics

ROOT=REPO/"tmp/calibration/20261010_mla_local_joint_e44"
NAMES=("ideal_current","local_half_current","local_full_current")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate-manifest",type=Path,default=ROOT/"candidate_manifest.json")
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--datasets",nargs="+",default=list(previous.m.DATASETS))
    p.add_argument("--keys",nargs="+");p.add_argument("--smoke",action="store_true")
    p.add_argument("--evaluated",action="store_true")
    p.add_argument("--label",default="E44_final")
    p.add_argument("--out",type=Path,default=ROOT/"validation/final_validation.json")
    args=p.parse_args();args.out.parent.mkdir(parents=True,exist_ok=True)
    manifest=previous.m.load(args.candidate_manifest)
    if manifest.get("experiment")!="E44" or any([c["name"] for c in d["candidates"]]!=list(NAMES) for d in manifest["datasets"]):
        raise ValueError("Expected E44 three frozen alpha0/.5/1 candidates")
    previous.run(args)
    report=previous.m.load(args.out);report["experiment"]="E44"
    report["scope"]="E44 frozen local alpha candidates; existing source/physical identity and independent saved arithmetic; no calibration/projector refit, RAW extraction or new score run"
    if args.evaluated:
        report["paired_statistics"]=paired_statistics(args)
        report["evaluated_outputs"]["totals"]={key:sum(row[key] for row in report["evaluated_outputs"]["datasets"]) for key in (
            "actual_observation_frames","method_state_support_frame_rows_recomputed","photo_diagnostic_rows",
            "coverage_rows","fit_parameter_rows","shared_training_corner_count")}
        complete=(report["complete_requested_roster"] and not report["evaluated_outputs"]["pending_datasets"]
                  and not report["intrinsic_outputs"]["pending_datasets"])
        if report["paired_statistics"]["status"]!="passed" or not complete:report["status"]="failed"
    previous.m.dump(args.out,report)
    print(json.dumps({key:report[key] for key in ("experiment","status","actual_packets","complete_requested_roster")},indent=2))
    if report["status"]!="passed":raise SystemExit(1)


if __name__=="__main__":main()
