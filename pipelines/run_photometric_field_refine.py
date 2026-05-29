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
from project_contracts import checkerboard_set, load_config, load_field_calibration, real_set


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a photometric-refined field calibration asset.")
    parser.add_argument("--config", default="configs.dataset_20251222")
    parser.add_argument("--set-names", nargs="+", default=["pointboard"])
    parser.add_argument("--stack-postfix", default=".tif")
    parser.add_argument("--allow-interp-fallback", action="store_true")
    parser.add_argument("--sample-offset", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=0, help="Per-source cap. 0 means all available samples.")
    parser.add_argument("--max-views", type=int, default=0, help="Non-center field view cap. 0 means all non-center field views.")
    parser.add_argument("--heldout-stride", type=int, default=0, help="Image-level held-out split per source. 0 disables held-out and uses all samples for fitting.")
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


def load_samples(args: argparse.Namespace, config: dict, nx: int, ny: int, nnum: int) -> tuple[list[dict], list[dict]]:
    if args.heldout_stride == 1 or args.heldout_stride < 0:
        raise ValueError("--heldout-stride must be 0 to disable held-out or greater than 1 for independent image-level validation.")
    rng = np.random.default_rng(args.seed)
    samples: list[dict] = []
    records: list[dict] = []
    for set_name in args.set_names:
        remap_dir = resolve_remap_dir(config, set_name)
        source_samples = list_depth_samples(
            remap_dir,
            args.max_samples,
            args.sample_offset,
            args.stack_postfix,
            args.allow_interp_fallback,
        )
        for source_pos, (name, stack_path, depth_path) in enumerate(source_samples):
            sample = prepare_sample_points(
                stack_path,
                depth_path,
                set_name=set_name,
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
            image_split = "heldout" if args.heldout_stride > 1 and (source_pos + 1) % args.heldout_stride == 0 else "fit"
            sample["image_split"] = image_split
            samples.append(sample)
            records.append(
                {
                    "set": set_name,
                    "name": name,
                    "image_split": image_split,
                    "points": int(len(sample["x"])),
                    "train_points": int(np.sum(sample["train"])),
                    "val_points": int(np.sum(~sample["train"])),
                    "stack_path": str(stack_path),
                    "depth_path": str(depth_path),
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
    stack_postfix: str,
) -> dict:
    mat = loadmat(str(source_mat_path))
    corner = np.asarray(mat["fieldoffset"], dtype=np.float64)
    final = corner.copy()
    delta_field = np.zeros_like(corner, dtype=np.float64)
    residual = delta_np.transpose(2, 1, 0, 3).astype(np.float64)
    delta_field[:, :, selected_local, :] = residual
    if stack_postfix == ".tif":
        final[:, :, selected_local, :] = -residual
        update_sign = "pre-fieldoffset domain: selected fieldoffset = -learned raw photometric residual; unselected views keep corner init"
    elif stack_postfix == "_interp.tif":
        final[:, :, selected_local, :] = corner[:, :, selected_local, :] - residual
        update_sign = "post-fieldoffset debug domain: selected fieldoffset = corner init - learned residual; unselected views keep corner init"
    else:
        raise ValueError(f"Unsupported stack_postfix for fieldoffset save semantics: {stack_postfix}")

    mat["fieldoffset_corner_init"] = corner
    mat["fieldoffset_photometric_delta"] = delta_field
    mat["fieldoffset_photometric"] = final
    mat["fieldoffset_photometric_minus_corner"] = final - corner
    mat["fieldoffset"] = final
    mat["photometric_selected_local_indices"] = selected_local.astype(np.int32) + 1
    mat["photometric_selected_viewidxs_zero_based"] = selected_viewidxs.astype(np.int32)
    mat["photometric_selected_uv_offsets"] = selected_uv.astype(np.float32)
    mat["photometric_update_sign"] = np.asarray([update_sign], dtype=object)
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
            base_train, base_train_obs = evaluate_loss(subset, baseline_delta, selected_viewidxs, selected_uv, "train", device)
            base_val, base_val_obs = evaluate_loss(subset, baseline_delta, selected_viewidxs, selected_uv, "val", device)
            final_train, final_train_obs = evaluate_loss(subset, delta, selected_viewidxs, selected_uv, "train", device)
            final_val, final_val_obs = evaluate_loss(subset, delta, selected_viewidxs, selected_uv, "val", device)
        base_val_float = float(base_val.detach().cpu())
        final_val_float = float(final_val.detach().cpu())
        out[set_name] = {
            "sample_count": int(len(subset)),
            "initial_train": float(base_train.detach().cpu()),
            "initial_held_out": base_val_float,
            "final_train": float(final_train.detach().cpu()),
            "final_held_out": final_val_float,
            "train_obs": int(final_train_obs or base_train_obs),
            "held_out_obs": int(final_val_obs or base_val_obs),
            "held_out_improvement_fraction": float((base_val_float - final_val_float) / max(base_val_float, 1e-9)),
        }
    return out


def evaluate_image_heldout(
    samples: list[dict],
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
            base, base_obs = evaluate_loss(subset, baseline_delta, selected_viewidxs, selected_uv, "all", device)
            final, final_obs = evaluate_loss(subset, delta, selected_viewidxs, selected_uv, "all", device)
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
    fit_samples = [sample for sample in samples if sample["image_split"] == "fit"]

    result = fit_cell_offsets(
        fit_samples,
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
        "set_names": args.set_names,
        "stack_postfix": args.stack_postfix,
        "allow_interp_fallback": bool(args.allow_interp_fallback),
        "heldout_stride": int(args.heldout_stride),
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
        "fit_by_source": evaluate_by_source(fit_samples, selected_viewidxs, selected_uv, delta, device),
        "image_heldout": evaluate_image_heldout(samples, selected_viewidxs, selected_uv, delta, device),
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
        args.stack_postfix,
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
