"""Register E41 component combinations on the existing five RAW batches."""
from __future__ import annotations

from configs.contracts import resolve_runtime_path

from configs.contracts import RUNS_ROOT
import json
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[3]
from configs.contracts import load_config, raw_asset_paths

ROOT = RUNS_ROOT / 'calibration/20261010_mla_components_e41'
DATASETS = ("20251031", "20251222", "20260524", "20260526", "20260526_2")
NAMES = ("ideal_current", "ncc_circle_affine_current", "spectral_seed_circle_current",
         "spectral_basis_circle_current", "exposure_robust_affine_current", "exposure_robust_spectral_current")


def main():
    indexes = [json.loads((ROOT / branch / "candidate_index.json").read_text(encoding="utf-8-sig"))
               for branch in ("spectral", "exposure")]
    datasets = []
    for dataset in DATASETS:
        source = "20251222" if dataset == "20251031" else dataset
        saved = raw_asset_paths(load_config("configs.dataset_" + dataset))["mla_centers_ideal"]
        shape = np.load(saved, mmap_mode="r").shape
        candidates = [dict(name="ideal_current", grid_yx0_path=str(saved), nan_fill="reject", role="baseline")]
        for index in indexes:
            matches = [r for r in index["datasets"] if r["dataset"] == source]
            if len(matches) != 1:
                raise ValueError("Each White source needs exactly one registration")
            candidates += matches[0]["candidates"]
        if tuple(r["name"] for r in candidates) != NAMES:
            raise ValueError("Six declared E41 combinations/order required")
        for row in candidates:
            a = np.load(resolve_runtime_path(row["grid_yx0_path"]), mmap_mode="r")
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError("Grid source identity/shape or finite coordinates differ")
        datasets.append(dict(dataset=dataset, white_source=source, baseline="ideal_current", candidates=candidates))
    result = dict(schema="E40_lattice_candidates_v1", experiment="E41", coordinate_order="YX", coordinate_base=0,
                  datasets=datasets, fitting="E40 exact encoded core9 observer and folds; train-only checker common support, same A/C and2Dfield; no scene fit",
                  source_scope="same389 bound RAW,142checker and247 real/mixed; five uniqueWhite incl0319, no0319 RAW geometry claim",
                  source_component_parameters="White-only fixed before scene scoring; no post-hoc combination selection",
                  production_asset_writes=False)
    (ROOT / "candidate_manifest.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(datasets=len(datasets), names=NAMES), indent=2))


if __name__ == "__main__":
    main()
