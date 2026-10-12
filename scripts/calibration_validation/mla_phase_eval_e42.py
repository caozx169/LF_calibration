"""Run E42's frozen continuous-center grids using the existing RAW evaluator."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

import cv2
from threadpoolctl import threadpool_limits

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO));sys.path.insert(0,str(Path(__file__).resolve().parent))
import mla_refine_eval_e40 as engine
from algorithms.robust_linear import fast_robust_linear
from mla_phase_candidates_e42 import ROOT


def provenance(root,datasets):
    out=Path(root)/"eval/intrinsic"
    observer="E42 five White-only continuous-center candidates, same encoded cornerSubPix; historical stored_public separate"
    scope="E42 source-bound core9;142 K frames/130 nativeSL frames, train-only radial2 K/rigidT, no absolute-center certification"
    for d in datasets:
        path=out/d/"summary.json";s=engine.load(path)
        s["observer_domains"]=observer;s["primary_scope"]=scope;engine.dump(path,s)
    path=out/"study_summary.json";s=engine.load(path)
    for row in s["summaries"]:
        row["observer_domains"]=observer;row["primary_scope"]=scope
    engine.dump(path,s)
    path=out/"validation.json";s=engine.load(path);s["observer_domain"]=observer;engine.dump(path,s)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("inspect","anchors","extract","evaluate","intrinsic"),required=True)
    p.add_argument("--candidate-manifest",type=Path,default=ROOT/"candidate_manifest.json")
    p.add_argument("--root",type=Path,default=ROOT);p.add_argument("--datasets",nargs="+",default=list(engine.DATASETS))
    p.add_argument("--keys",nargs="+");p.add_argument("--set-types",nargs="+",choices=("checker","real"))
    p.add_argument("--limit",type=int);p.add_argument("--recompute",action="store_true")
    args=p.parse_args();cv2.setNumThreads(4);threadpool_limits(1)
    engine.fast_robust_linear=fast_robust_linear
    specs=engine.candidate_specs(args.candidate_manifest,args.datasets)
    getattr(engine,args.phase)(args,specs)
    if args.phase=="intrinsic":provenance(args.root,args.datasets)


if __name__=="__main__":main()
