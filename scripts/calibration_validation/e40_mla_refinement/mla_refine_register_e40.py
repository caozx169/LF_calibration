"""Register White-only E40 grids for an existing-source RAW comparison."""
from __future__ import annotations

from configs.contracts import resolve_runtime_path

from configs.contracts import RUNS_ROOT
import argparse
import json
import sys
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[3]
from configs.contracts import load_config,raw_asset_paths

ROOT=RUNS_ROOT / 'calibration/20261010_mla_refinement_e40'
DATASETS=["20251031","20251222","20260524","20260526","20260526_2"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extra-index",nargs="*",type=Path,default=[])
    p.add_argument("--output",type=Path,default=ROOT/"candidate_manifest.json")
    p.add_argument("--datasets",nargs="+",choices=DATASETS,default=DATASETS)
    args=p.parse_args()
    indexes=[json.loads(path.read_text(encoding="utf-8")) for path in args.extra_index]
    registered=[];checks=[]
    for dataset in args.datasets:
        assets=raw_asset_paths(load_config("configs.dataset_"+dataset))
        ideal=Path(assets["mla_centers_ideal"])
        local=ideal.parent/"mla_centers_local.npy"
        candidates=[dict(name="ideal_current",grid_yx0_path=str(ideal),nan_fill="reject",role="baseline"),
                    dict(name="savedlocal_current",grid_yx0_path=str(local),nan_fill="saved_ideal",role="control")]
        white_source="20251222" if dataset=="20251031" else dataset
        for index,source in zip(indexes,args.extra_index):
            entries=[r for r in index["datasets"] if r["dataset"]==white_source]
            if len(entries)!=1:raise ValueError(f"Need exactly one White registration: {source} {white_source}")
            for row in entries[0]["candidates"]:
                row=dict(row)
                path=Path(resolve_runtime_path(row["grid_yx0_path"]))
                if not path.is_absolute():path=source.parent/path
                row["grid_yx0_path"]=str(path.resolve())
                candidates.append(row)
        names=[r["name"] for r in candidates]
        if len(names)!=len(set(names)):raise ValueError("Repeated frontend name")
        shape=np.load(ideal,mmap_mode="r").shape
        for row in candidates:
            path=Path(resolve_runtime_path(row["grid_yx0_path"]))
            grid=np.load(path,mmap_mode="r")
            if grid.shape!=shape:raise ValueError(f"Grid identity shape mismatch {path}")
            finite=np.isfinite(grid).all(-1)
            if row.get("nan_fill","reject")=="reject" and not finite.all():
                raise ValueError(f"Nonfinite declared complete candidate {path}")
            checks.append(dict(dataset=dataset,name=row["name"],shape=list(shape),
                               finite_centers=int(finite.sum()),requested_centers=int(finite.size)))
        registered.append(dict(dataset=dataset,white_source=white_source,baseline="ideal_current",candidates=candidates))
    name_sets=[tuple(r["name"] for r in d["candidates"]) for d in registered]
    if len(set(name_sets))!=1:raise ValueError("All scene batches require identical declared candidate order")
    result=dict(schema="E40_lattice_candidates_v1",coordinate_order="YX",coordinate_base=0,
        datasets=registered,registration_checks=checks,
        input_scope="E39 source-bound389 RAW inputs / E38 physical point identities; five scene batches, 0319 White-only",
        angular_scope="same actual core9 UV as each E38 packet, +/-1,+/-2 cardinal cross; no expanded-angle claim",
        photometric_scope="same current flat-field rule, per-lattice all81 P99.95 normalization, actual source encoding and fixed badmask",
        fitting="only training checker poses fit A/C+same3x4 full2Dfield; matched five-fold roster; scene samples never fit",
        selection="candidate generation from White/synthetic only; no parameters selected by scene test scores",
        accuracy_scope="conditional existing SL geometry reference; frontend-specific K/T validation separate; not absolute microlens-center truth")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(dict(path=str(args.output),datasets=len(registered),candidates=list(name_sets[0])),ensure_ascii=False))


if __name__=="__main__":main()
