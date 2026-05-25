from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat


def _center_value(arr: np.ndarray) -> float:
    """Return the center block value from a 2D field coefficient map."""
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D coefficient map, got shape {arr.shape}")
    center_x = round(arr.shape[0] / 2) - 1
    center_y = round(arr.shape[1] / 2) - 1
    return float(arr[center_x, center_y])


def export_compat_coef(field_calibration_mat: Path, output_path: Path | None = None) -> Path:
    """Export legacy coef.mat from a field_calibration.mat asset.

    The legacy downstream convention uses the opposite normalized disparity
    sign: ``-(fielda / (z + fieldb) + fieldc)``. Therefore only ``a`` and
    ``c`` change sign; ``b`` remains in the depth denominator unchanged.
    """
    field_calibration_mat = Path(field_calibration_mat)
    output_path = Path(output_path) if output_path is not None else field_calibration_mat.parent / "coef.mat"
    mat = loadmat(field_calibration_mat, variable_names=["fielda", "fieldb", "fieldc"])
    missing = [key for key in ("fielda", "fieldb", "fieldc") if key not in mat]
    if missing:
        raise KeyError(f"{field_calibration_mat} missing required keys: {missing}")

    coef = {
        "a": np.array([[-_center_value(mat["fielda"])]], dtype=np.float64),
        "b": np.array([[_center_value(mat["fieldb"])]], dtype=np.float64),
        "c": np.array([[-_center_value(mat["fieldc"])]], dtype=np.float64),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    savemat(output_path, coef)
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("field_calibration_mat", type=Path)
    parser.add_argument("--output", type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_path = export_compat_coef(args.field_calibration_mat, args.output)
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
