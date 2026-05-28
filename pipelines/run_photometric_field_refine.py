from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat, savemat

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms.photometric_field_refine import (
    fit_cell_offsets,
    list_depth_samples,
    prepare_sample_points,
    prepare_sample_tensors,
    select_field_views,
)
from project_contracts import load_config, load_field_calibration, real_set


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a photometric-refined field calibration asset.")
    parser.add_argument("--config", default="configs.dataset_20251222")
    parser.add_argument("--set-name", default="pointboard")
    parser.add_argument("--sample-offset", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--max-views", type=int, default=24)
    parser.add_argument("--points-per-cell", type=int, default=256)
    parser.add_argument("--gradient-percentile", type=float, default=88.0)
    parser.add_argument("--depth-edge-mm", type=float, default=35.0)
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--smooth-weight", type=float, default=0.02)
    parser.add_argument("--mag-weight", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--output-mat", type=Path, default=None)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--compare-debug-mat", type=Path, default=Path("debug/photometric_warp_probe/field_calibration_photometric_probe.mat"))
    return parser


def load_samples(args: argparse.Namespace, config: dict, nx: int, ny: int, nnum: int) -> tuple[list[dict], list[dict]]:
    if args.set_name != "pointboard":
        raise ValueError("Production photometric refinement is currently restricted to pointboard remap stacks.")
    remap_dir = real_set(config, "pointboard")["output_dir"]
    rng = np.random.default_rng(args.seed)
    samples: list[dict] = []
    records: list[dict] = []
    for name, stack_path, depth_path in list_depth_samples(remap_dir, args.max_samples, args.sample_offset):
        sample = prepare_sample_points(
            stack_path,
            depth_path,
            set_name=args.set_name,
            sample_name=name,
            nnum=nnum,
            nx=nx,
            ny=ny,
            points_per_cell=args.points_per_cell,
            grad_percentile=args.gradient_percentile,
            depth_edge_mm=args.depth_edge_mm,
            rng=rng,
        )
        if sample is None:
            continue
        samples.append(sample)
        records.append(
            {
                "set": args.set_name,
                "name": name,
                "points": int(len(sample["x"])),
                "train_points": int(np.sum(sample["train"])),
                "val_points": int(np.sum(~sample["train"])),
                "stack_path": str(stack_path),
                "depth_path": str(depth_path),
            }
        )
    if not samples:
        raise RuntimeError("No usable samples found for photometric refinement.")
    return samples, records


def save_photometric_asset(
    source_mat_path: Path,
    output_mat_path: Path,
    selected_local: np.ndarray,
    selected_viewidxs: np.ndarray,
    selected_uv: np.ndarray,
    delta_np: np.ndarray,
    summary: dict,
) -> dict:
    mat = loadmat(str(source_mat_path))
    corner = np.asarray(mat["fieldoffset"], dtype=np.float64)
    final = corner.copy()
    delta_field = np.zeros_like(corner, dtype=np.float64)
    residual = delta_np.transpose(2, 1, 0, 3).astype(np.float64)
    delta_field[:, :, selected_local, :] = residual
    final[:, :, selected_local, :] = corner[:, :, selected_local, :] - residual

    mat["fieldoffset_corner_init"] = corner
    mat["fieldoffset_photometric_delta"] = delta_field
    mat["fieldoffset_photometric"] = final
    mat["fieldoffset"] = final
    mat["photometric_selected_local_indices"] = selected_local.astype(np.int32) + 1
    mat["photometric_selected_viewidxs_zero_based"] = selected_viewidxs.astype(np.int32)
    mat["photometric_selected_uv_offsets"] = selected_uv.astype(np.float32)
    mat["photometric_update_sign"] = np.asarray(["fieldoffset = fieldoffset_corner_init - fieldoffset_photometric_delta"], dtype=object)
    mat["photometric_summary_json"] = np.asarray([json.dumps(summary, sort_keys=True)], dtype=object)

    output_mat_path.parent.mkdir(parents=True, exist_ok=True)
    savemat(str(output_mat_path), {k: v for k, v in mat.items() if not k.startswith("__")})
    return {
        "path": str(output_mat_path),
        "selected_views": int(len(selected_local)),
        "fieldoffset_shape": list(final.shape),
        "delta_norm_px": {
            "mean": float(np.mean(np.linalg.norm(delta_field, axis=-1))),
            "p95": float(np.percentile(np.linalg.norm(delta_field, axis=-1), 95)),
            "max": float(np.max(np.linalg.norm(delta_field, axis=-1))),
        },
    }


def compare_debug_asset(output_mat: Path, debug_mat: Path) -> dict | None:
    if not debug_mat.exists():
        return None
    prod = loadmat(str(output_mat), variable_names=["fieldoffset"])
    dbg = loadmat(str(debug_mat), variable_names=["fieldoffset"])
    diff = np.asarray(prod["fieldoffset"], dtype=np.float64) - np.asarray(dbg["fieldoffset"], dtype=np.float64)
    return {
        "debug_mat": str(debug_mat),
        "max_abs_fieldoffset_diff": float(np.max(np.abs(diff))),
        "rms_fieldoffset_diff": float(np.sqrt(np.mean(diff * diff))),
    }


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    preprocess = config["preprocess"]
    nnum = int(preprocess["Nnum"])
    field = load_field_calibration(config)
    fielda = np.asarray(field["fielda"], dtype=np.float32)
    fieldb = np.asarray(field["fieldb"], dtype=np.float32)
    fieldc = np.asarray(field["fieldc"], dtype=np.float32)
    nx, ny = fielda.shape
    selected_local, selected_viewidxs, selected_uv = select_field_views(field, nnum, args.max_views)

    samples, sample_records = load_samples(args, config, nx, ny, nnum)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prepare_sample_tensors(samples, selected_viewidxs, fielda, fieldb, fieldc, device)

    result = fit_cell_offsets(
        samples,
        selected_viewidxs,
        selected_uv,
        ny,
        nx,
        args.iterations,
        args.lr,
        args.smooth_weight,
        args.mag_weight,
        device,
    )
    delta = result["delta"]
    if delta is None:
        raise RuntimeError("cell_offset fit did not produce a delta tensor.")
    delta_np = delta.detach().cpu().numpy()

    summary = {
        "config": args.config,
        "set_name": args.set_name,
        "samples": sample_records,
        "device": str(device),
        "selected_views": [
            {"field_local_index_zero_based": int(local), "viewidx": int(viewidx), "uv_v": float(uv[0]), "uv_u": float(uv[1])}
            for local, viewidx, uv in zip(selected_local, selected_viewidxs, selected_uv)
        ],
        "cell_grid": {"nx": int(nx), "ny": int(ny)},
        "fit": {
            "initial_train": float(result["initial_train"]),
            "initial_held_out": float(result["initial_held_out"]),
            "final_train": float(result["final_train"]),
            "final_held_out": float(result["final_held_out"]),
            "best_iter": int(result["best_iter"]),
            "held_out_improvement_fraction": float(
                (float(result["initial_held_out"]) - float(result["final_held_out"]))
                / max(float(result["initial_held_out"]), 1e-9)
            ),
        },
    }

    field_asset_dir = config["paths"]["field_calib"]["asset_dir"]
    output_mat = args.output_mat or (field_asset_dir / "field_calibration_photometric.mat")
    summary_json = args.summary_json or (field_asset_dir / "photometric_field_refine_summary.json")
    asset_info = save_photometric_asset(
        field_asset_dir / "field_calibration.mat",
        output_mat,
        selected_local,
        selected_viewidxs,
        selected_uv,
        delta_np,
        summary,
    )
    summary["asset"] = asset_info
    summary["debug_asset_compare"] = compare_debug_asset(output_mat, args.compare_debug_mat)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
