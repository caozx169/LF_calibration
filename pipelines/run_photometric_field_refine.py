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
    evaluate_loss,
    fit_cell_offsets,
    list_depth_samples,
    prepare_sample_points,
    prepare_sample_tensors,
    select_field_views,
)
from algorithms.field_diagnostics import generate_field_diagnostics
from project_contracts import checkerboard_set, load_config, load_field_calibration, real_set, resolve_viewidxs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a photometric-refined field calibration asset.")
    parser.add_argument("--config", default="configs.dataset_20251222")
    parser.add_argument("--set-names", nargs="+", default=None)
    parser.add_argument("--sample-offset", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=0, help="Per-source cap. 0 means all available samples.")
    parser.add_argument("--max-views", type=int, default=0, help="Non-center field view cap. 0 means all non-center field views.")
    parser.add_argument("--heldout-stride", type=int, default=0, help="Optional image-level held-out split per source. 0 is the production default: use all samples for fitting.")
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
    parser.add_argument("--compare-debug-mat", type=Path, default=None)
    parser.add_argument("--diagnostics-dir", type=Path, default=None)
    parser.add_argument("--skip-diagnostics", action="store_true")
    return parser


def resolve_remap_dir(config: dict, set_name: str) -> Path:
    try:
        return real_set(config, set_name)["output_dir"]
    except KeyError:
        pass
    try:
        return checkerboard_set(config, set_name)["preprocess_dir"]
    except KeyError as exc:
        raise KeyError(f"Unknown real/checkerboard set for photometric refinement: {set_name}") from exc


def resolve_stack_viewidxs(config: dict, set_name: str, nnum: int) -> np.ndarray:
    try:
        real_set(config, set_name)
        view_spec = config["preprocess"]["view_spec"]
    except KeyError:
        checkerboard_set(config, set_name)
        view_spec = config["checkerboard"]["view_spec"]
    return np.asarray(resolve_viewidxs(view_spec, nnum), dtype=np.int64)


def load_samples(
    args: argparse.Namespace,
    config: dict,
    nx: int,
    ny: int,
    nnum: int,
    selected_viewidxs: np.ndarray,
) -> tuple[list[dict], list[dict]]:
    if args.heldout_stride == 1 or args.heldout_stride < 0:
        raise ValueError("--heldout-stride must be 0 for full-sample fitting or greater than 1 for explicit image-level validation.")
    rng = np.random.default_rng(args.seed)
    samples: list[dict] = []
    records: list[dict] = []
    for set_name in args.set_names:
        remap_dir = resolve_remap_dir(config, set_name)
        stack_viewidxs = resolve_stack_viewidxs(config, set_name, nnum)
        source_samples = list_depth_samples(
            remap_dir,
            args.max_samples,
            args.sample_offset,
        )
        for source_pos, (name, stack_path, depth_path) in enumerate(source_samples):
            sample = prepare_sample_points(
                stack_path,
                depth_path,
                set_name=set_name,
                sample_name=name,
                stack_viewidxs=stack_viewidxs,
                selected_viewidxs=selected_viewidxs,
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
            image_split = "heldout" if args.heldout_stride > 1 and (source_pos + 1) % args.heldout_stride == 0 else "fit"
            sample["image_split"] = image_split
            samples.append(sample)
            records.append(
                {
                    "set": set_name,
                    "name": name,
                    "image_split": image_split,
                    "points": int(len(sample["x"])),
                    "stack_path": str(stack_path),
                    "depth_path": str(depth_path),
                    "stack_viewidxs_zero_based": stack_viewidxs.astype(int).tolist(),
                }
            )
    if not samples:
        raise RuntimeError("No usable samples found for photometric refinement.")
    if not any(sample["image_split"] == "fit" for sample in samples):
        raise RuntimeError("Image-level split produced no fit samples.")
    if args.heldout_stride > 1 and not any(sample["image_split"] == "heldout" for sample in samples):
        raise RuntimeError("Image-level split produced no held-out samples.")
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
    photometric_delta = delta_np.transpose(2, 1, 0, 3).astype(np.float64)
    delta_field[:, :, selected_local, :] = photometric_delta
    final[:, :, selected_local, :] = corner[:, :, selected_local, :] + photometric_delta

    mat["fieldoffset_corner_init"] = corner
    mat["fieldoffset_photometric_delta"] = delta_field
    mat["fieldoffset_photometric"] = final
    mat["fieldoffset_photometric_minus_corner"] = final - corner
    mat["fieldoffset"] = final
    mat["photometric_selected_local_indices"] = selected_local.astype(np.int32) + 1
    mat["photometric_selected_viewidxs_zero_based"] = selected_viewidxs.astype(np.int32)
    mat["photometric_selected_uv_offsets"] = selected_uv.astype(np.float32)
    mat["photometric_refine_semantics"] = np.asarray(
        ["input .tif is pre-fieldoffset; optimize photometric_delta around corner fieldoffset; final fieldoffset = corner + photometric_delta"],
        dtype=object,
    )
    mat["photometric_summary_json"] = np.asarray([json.dumps(summary, sort_keys=True)], dtype=object)

    output_mat_path.parent.mkdir(parents=True, exist_ok=True)
    savemat(str(output_mat_path), {k: v for k, v in mat.items() if not k.startswith("__")})
    return {
        "path": str(output_mat_path),
        "selected_views": int(len(selected_local)),
        "fieldoffset_shape": list(final.shape),
        "learned_residual_norm_px": {
            "mean": float(np.mean(np.linalg.norm(delta_field, axis=-1))),
            "p95": float(np.percentile(np.linalg.norm(delta_field, axis=-1), 95)),
            "max": float(np.max(np.linalg.norm(delta_field, axis=-1))),
        },
        "final_minus_corner_norm_px": {
            "mean": float(np.mean(np.linalg.norm(final - corner, axis=-1))),
            "p95": float(np.percentile(np.linalg.norm(final - corner, axis=-1), 95)),
            "max": float(np.max(np.linalg.norm(final - corner, axis=-1))),
        },
    }


def compare_debug_asset(output_mat: Path, debug_mat: Path | None) -> dict | None:
    if debug_mat is None or not debug_mat.exists():
        return None
    prod = loadmat(str(output_mat), variable_names=["fieldoffset"])
    dbg = loadmat(str(debug_mat), variable_names=["fieldoffset"])
    diff = np.asarray(prod["fieldoffset"], dtype=np.float64) - np.asarray(dbg["fieldoffset"], dtype=np.float64)
    return {
        "debug_mat": str(debug_mat),
        "max_abs_fieldoffset_diff": float(np.max(np.abs(diff))),
        "rms_fieldoffset_diff": float(np.sqrt(np.mean(diff * diff))),
    }


def evaluate_by_source(
    samples: list[dict],
    corner_offsets: torch.Tensor,
    selected_viewidxs: np.ndarray,
    selected_uv: np.ndarray,
    delta: torch.Tensor,
    device: torch.device,
) -> dict:
    baseline_delta = torch.zeros_like(delta)
    out = {}
    for set_name in sorted({str(sample["set"]) for sample in samples}):
        subset = [sample for sample in samples if sample["set"] == set_name]
        with torch.no_grad():
            initial, initial_obs = evaluate_loss(subset, corner_offsets, baseline_delta, selected_viewidxs, selected_uv, device)
            final, final_obs = evaluate_loss(subset, corner_offsets, delta, selected_viewidxs, selected_uv, device)
        initial_float = float(initial.detach().cpu())
        final_float = float(final.detach().cpu())
        out[set_name] = {
            "sample_count": int(len(subset)),
            "initial_loss": initial_float,
            "final_loss": final_float,
            "obs": int(final_obs or initial_obs),
            "improvement_fraction": float((initial_float - final_float) / max(initial_float, 1e-9)),
        }
    return out


def evaluate_image_heldout(
    samples: list[dict],
    corner_offsets: torch.Tensor,
    selected_viewidxs: np.ndarray,
    selected_uv: np.ndarray,
    delta: torch.Tensor,
    device: torch.device,
) -> dict:
    baseline_delta = torch.zeros_like(delta)
    heldout = [sample for sample in samples if sample["image_split"] == "heldout"]
    fit = [sample for sample in samples if sample["image_split"] == "fit"]
    groups = {"all_fit_images": fit, "all_heldout_images": heldout}
    for set_name in sorted({str(sample["set"]) for sample in samples}):
        groups[f"{set_name}_fit_images"] = [sample for sample in fit if sample["set"] == set_name]
        groups[f"{set_name}_heldout_images"] = [sample for sample in heldout if sample["set"] == set_name]

    out = {}
    for name, subset in groups.items():
        if not subset:
            continue
        with torch.no_grad():
            base, base_obs = evaluate_loss(subset, corner_offsets, baseline_delta, selected_viewidxs, selected_uv, device)
            final, final_obs = evaluate_loss(subset, corner_offsets, delta, selected_viewidxs, selected_uv, device)
        base_float = float(base.detach().cpu())
        final_float = float(final.detach().cpu())
        out[name] = {
            "sample_count": int(len(subset)),
            "initial_all_points": base_float,
            "final_all_points": final_float,
            "obs": int(final_obs or base_obs),
            "improvement_fraction": float((base_float - final_float) / max(base_float, 1e-9)),
        }
    return out


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    photometric_cfg = config["photometric_refine"]
    set_names = args.set_names if args.set_names is not None else photometric_cfg["sets"]
    preprocess = config["preprocess"]
    nnum = int(preprocess["Nnum"])
    field = load_field_calibration(config)
    model_a = np.asarray(field["a"], dtype=np.float32)
    model_b = np.asarray(field["b"], dtype=np.float32)
    model_c = np.asarray(field["c"], dtype=np.float32)
    fieldoffset = np.asarray(field["fieldoffset"], dtype=np.float32)
    nx, ny = model_a.shape
    selected_local, selected_viewidxs, selected_uv = select_field_views(field, nnum, args.max_views)
    corner_offsets_np = fieldoffset[:, :, selected_local, :].transpose(2, 1, 0, 3).copy()

    args.set_names = set_names
    samples, sample_records = load_samples(args, config, nx, ny, nnum, selected_viewidxs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prepare_sample_tensors(samples, selected_viewidxs, model_a, model_b, model_c, device)
    corner_offsets = torch.as_tensor(corner_offsets_np, dtype=torch.float32, device=device)
    fit_samples = [sample for sample in samples if sample["image_split"] == "fit"]

    result = fit_cell_offsets(
        fit_samples,
        corner_offsets,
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
        "set_names": set_names,
        "input_stack_semantics": ".tif is the pre-fieldoffset input domain",
        "fieldoffset_refine_semantics": "corner init plus photometric_delta",
        "heldout_stride": int(args.heldout_stride),
        "samples": sample_records,
        "device": str(device),
        "selected_views": [
            {"field_local_index_zero_based": int(local), "viewidx": int(viewidx), "uv_v": float(uv[0]), "uv_u": float(uv[1])}
            for local, viewidx, uv in zip(selected_local, selected_viewidxs, selected_uv)
        ],
        "cell_grid": {"nx": int(nx), "ny": int(ny)},
        "fit": {
            "initial_loss": float(result["initial_loss"]),
            "final_loss": float(result["final_loss"]),
            "best_iter": int(result["best_iter"]),
            "obs": int(result["obs"]),
            "improvement_fraction": float((float(result["initial_loss"]) - float(result["final_loss"])) / max(float(result["initial_loss"]), 1e-9)),
        },
        "fit_by_source": evaluate_by_source(fit_samples, corner_offsets, selected_viewidxs, selected_uv, delta, device),
    }
    if args.heldout_stride > 1:
        summary["image_heldout"] = evaluate_image_heldout(samples, corner_offsets, selected_viewidxs, selected_uv, delta, device)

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
    if not args.skip_diagnostics:
        diagnostics_dir = args.diagnostics_dir or (field_asset_dir / "diagnostics_compact")
        summary["field_diagnostics"] = generate_field_diagnostics(
            field_asset_dir / "field_calibration.mat",
            diagnostics_dir,
            output_mat,
        )
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
