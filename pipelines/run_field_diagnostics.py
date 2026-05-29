from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms.field_diagnostics import generate_field_diagnostics
from project_contracts import load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate compact field-calibration diagnosis figures.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--field-mat", type=Path, default=None)
    parser.add_argument("--photometric-mat", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=12)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    asset_dir = config["paths"]["field_calib"]["asset_dir"]
    field_mat = args.field_mat or (asset_dir / "field_calibration.mat")
    photometric_mat = args.photometric_mat
    if photometric_mat is None:
        candidate = asset_dir / "field_calibration_photometric.mat"
        photometric_mat = candidate if candidate.exists() else None
    output_dir = args.output_dir or (asset_dir / "diagnostics_compact")
    result = generate_field_diagnostics(field_mat, output_dir, photometric_mat, args.top_k)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
