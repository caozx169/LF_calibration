from __future__ import annotations

import argparse
import json
import sys
import time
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
    prepare_batched_data,
    prepare_sample_points,
    prepare_sample_tensors,
    select_field_views,
)
from algorithms.field_diagnostics import generate_field_diagnostics
from project_contracts import load_config, load_field_calibration, resolve_set, resolve_viewidxs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a photometric-refined field calibration asset.")
    parser.add_argument("--config", default="configs.dataset_20251222")
    parser.add_argument("--set-names", nargs="+", default=None)
    parser.add_argument(
        "--sample-list",
        action="append",
        default=[],
        metavar="SET=PATH",
        help=(
            "Per-set sample allowlist override. May be repeated. "
            "Sets with an allowlist use only listed sample names; unlisted sets use all samples."
        ),
    )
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
    parser.add_argument("--dry-run-samples", action="store_true", help="Print selected sample records and exit before loading images or fitting.")
    return parser


def resolve_remap_dir(config: dict, set_name: str) -> Path:
    dataset, kind = resolve_set(config, set_name)
    return dataset["output_dir"] if kind == "real" else dataset["preprocess_dir"]


def resolve_stack_viewidxs(config: dict, set_name: str, nnum: int) -> np.ndarray:
    _dataset, kind = resolve_set(config, set_name)
    view_spec = config["preprocess"]["view_spec"] if kind == "real" else config["checkerboard"]["view_spec"]
    return np.asarray(resolve_viewidxs(view_spec, nnum), dtype=np.int64)


def normalize_sample_name(raw: str) -> str:
    name = Path(raw.strip()).name
    for suffix in ("_z_proj.tif", "_interp.tif", ".tif"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name.strip()


def read_sample_list(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Sample list does not exist: {path}")
    samples: list[str] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        value = line.split("#", 1)[0].strip()
        if not value:
            continue
        name = normalize_sample_name(value)
        if not name:
            continue
        if name in seen:
            raise ValueError(f"Duplicate sample '{name}' in {path} line {line_number}")
        seen.add(name)
        samples.append(name)
    if not samples:
        raise ValueError(f"Sample list is empty: {path}")
    return samples


def resolve_repo_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def load_sample_lists(photometric_cfg: dict, overrides: list[str]) -> dict[str, dict]:
    entries: dict[str, Path] = {}
    for set_name, path_value in photometric_cfg.get("sample_lists", {}).items():
        entries[str(set_name)] = resolve_repo_path(path_value)
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"--sample-list must use SET=PATH format, got: {override}")
        set_name, path_value = override.split("=", 1)
        set_name = set_name.strip()
        if not set_name:
            raise ValueError(f"--sample-list missing set name: {override}")
        entries[set_name] = resolve_repo_path(path_value.strip())

    return {
        set_name: {
            "path": path,
            "samples": read_sample_list(path),
        }
        for set_name, path in entries.items()
    }


def sample_selection_summary(sample_lists: dict[str, dict]) -> dict:
    return {
        "mode": "per_set_allowlist",
        "default_for_unlisted_sets": "all",
        "constrained_sets": sorted(sample_lists),
        "sample_lists": {set_name: str(entry["path"]) for set_name, entry in sorted(sample_lists.items())},
    }


def select_source_samples(
    args: argparse.Namespace,
    set_name: str,
    remap_dir: Path,
) -> tuple[list[tuple[str, Path, Path]], dict]:
    sample_lists: dict[str, dict] = getattr(args, "sample_lists", {})
    allowlist = sample_lists.get(set_name)
    if allowlist is None:
        return (
            list_depth_samples(remap_dir, args.max_samples, args.sample_offset),
            {
                "mode": "all",
                "sample_list_path": None,
            },
        )

    all_samples = list_depth_samples(remap_dir, 0, 0)
    by_name = {name: (name, stack_path, depth_path) for name, stack_path, depth_path in all_samples}
    listed_names = list(allowlist["samples"])
    missing = [name for name in listed_names if name not in by_name]
    if missing:
        raise FileNotFoundError(
            f"Sample list for set '{set_name}' contains samples without matching .tif/_z_proj.tif pairs "
            f"in {remap_dir}: {missing}"
        )

    selected = [by_name[name] for name in listed_names]
    if args.sample_offset > 0:
        selected = selected[args.sample_offset :]
    if args.max_samples > 0:
        selected = selected[: args.max_samples]

    return (
        selected,
        {
            "mode": "allowlist",
            "sample_list_path": str(allowlist["path"]),
            "listed_count": len(listed_names),
        },
    )


def collect_selected_sample_records(args: argparse.Namespace, config: dict, nnum: int) -> list[dict]:
    records: list[dict] = []
    for set_name in args.set_names:
        remap_dir = resolve_remap_dir(config, set_name)
        stack_viewidxs = resolve_stack_viewidxs(config, set_name, nnum)
        source_samples, selection = select_source_samples(args, set_name, remap_dir)
        for source_pos, (name, stack_path, depth_path) in enumerate(source_samples):
            image_split = "heldout" if args.heldout_stride > 1 and (source_pos + 1) % args.heldout_stride == 0 else "fit"
            records.append(
                {
                    "set": set_name,
                    "name": name,
                    "image_split": image_split,
                    "selection_mode": selection["mode"],
                    "sample_list_path": selection["sample_list_path"],
                    "stack_path": str(stack_path),
                    "depth_path": str(depth_path),
                    "stack_viewidxs_zero_based": stack_viewidxs.astype(int).tolist(),
                }
            )
    return records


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
    total_loaded = 0
    for set_name in args.set_names:
        remap_dir = resolve_remap_dir(config, set_name)
        stack_viewidxs = resolve_stack_viewidxs(config, set_name, nnum)
        source_samples, selection = select_source_samples(args, set_name, remap_dir)
        print(f"  [{set_name}] {len(source_samples)} samples from {remap_dir}", flush=True)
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
                print(f"    {source_pos+1}/{len(source_samples)} {name} -> skipped", flush=True)
                continue
            image_split = "heldout" if args.heldout_stride > 1 and (source_pos + 1) % args.heldout_stride == 0 else "fit"
            sample["image_split"] = image_split
            samples.append(sample)
            total_loaded += 1
            print(f"    {source_pos+1}/{len(source_samples)} {name} -> {len(sample['x'])} pts ({image_split})", flush=True)
            records.append(
                {
                    "set": set_name,
                    "name": name,
                    "image_split": image_split,
                    "selection_mode": selection["mode"],
                    "sample_list_path": selection["sample_list_path"],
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
    batch: dict | None = None,
) -> dict:
    from algorithms.photometric_field_refine import evaluate_loss_batched
    baseline_delta = torch.zeros_like(delta)
    out = {}
    for set_name in sorted({str(sample["set"]) for sample in samples}):
        if batch is not None:
            mask = torch.tensor(
                [s["set"] == set_name for s in samples], dtype=torch.bool, device=device,
            )
            with torch.no_grad():
                initial, initial_obs = evaluate_loss_batched(batch, corner_offsets, baseline_delta, selected_uv, device, sample_mask=mask)
                final, final_obs = evaluate_loss_batched(batch, corner_offsets, delta, selected_uv, device, sample_mask=mask)
        else:
            subset = [sample for sample in samples if sample["set"] == set_name]
            with torch.no_grad():
                initial, initial_obs = evaluate_loss(subset, corner_offsets, baseline_delta, selected_viewidxs, selected_uv, device)
                final, final_obs = evaluate_loss(subset, corner_offsets, delta, selected_viewidxs, selected_uv, device)
        initial_float = float(initial.detach().cpu())
        final_float = float(final.detach().cpu())
        out[set_name] = {
            "sample_count": int(sum(1 for s in samples if s["set"] == set_name)),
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
    args.set_names = set_names
    args.sample_lists = load_sample_lists(photometric_cfg, args.sample_list)
    preprocess = config["preprocess"]
    nnum = int(preprocess["Nnum"])
    if args.dry_run_samples:
        sample_records = collect_selected_sample_records(args, config, nnum)
        print(
            json.dumps(
                {
                    "config": args.config,
                    "set_names": set_names,
                    "sample_selection": sample_selection_summary(args.sample_lists),
                    "sample_count_by_source": {
                        set_name: sum(1 for record in sample_records if record["set"] == set_name)
                        for set_name in set_names
                    },
                    "samples": sample_records,
                },
                indent=2,
            )
        )
        return

    t0 = time.time()
    print(f"Loading field calibration ...", flush=True)
    field = load_field_calibration(config)
    model_a = np.asarray(field["a"], dtype=np.float32)
    model_b = np.asarray(field["b"], dtype=np.float32)
    model_c = np.asarray(field["c"], dtype=np.float32)
    fieldoffset = np.asarray(field["fieldoffset"], dtype=np.float32)
    nx, ny = model_a.shape
    selected_local, selected_viewidxs, selected_uv = select_field_views(field, nnum, args.max_views)
    corner_offsets_np = fieldoffset[:, :, selected_local, :].transpose(2, 1, 0, 3).copy()
    print(f"  grid {nx}x{ny}, {len(selected_viewidxs)} views selected [{time.time()-t0:.1f}s]", flush=True)

    print(f"Loading samples ...", flush=True)
    samples, sample_records = load_samples(args, config, nx, ny, nnum, selected_viewidxs)
    print(f"  {len(samples)} samples loaded [{time.time()-t0:.1f}s]", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fit_samples = [sample for sample in samples if sample["image_split"] == "fit"]
    corner_offsets = torch.as_tensor(corner_offsets_np, dtype=torch.float32, device=device)

    # Try vectorized batch path first; fall back to legacy streaming if OOM
    batch = None
    if device.type == "cuda":
        V_est = len(selected_viewidxs)
        mem_gb = len(fit_samples) * V_est * 768 * 1024 * 2 / 1e9  # fp16 stacks estimate
        print(f"Attempting batched eval ({len(fit_samples)} samples, ~{mem_gb:.1f} GB stacks) ...", flush=True)
        try:
            batch = prepare_batched_data(fit_samples, model_a, model_b, model_c, device)
            print(f"  batched: {batch['N']}x{batch['V']}x{batch['H']}x{batch['W']} fp16 on {device} [{time.time()-t0:.1f}s]", flush=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            batch = None
            print(f"  CUDA OOM — falling back to legacy streaming eval", flush=True)

    if batch is None:
        print(f"Preparing legacy per-sample tensors on {device} ...", flush=True)
        prepare_sample_tensors(samples, selected_viewidxs, model_a, model_b, model_c, device)
        print(f"  done [{time.time()-t0:.1f}s]", flush=True)

    print(f"Fitting ({args.iterations} iterations, {len(fit_samples)} fit samples) ...", flush=True)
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
        batch=batch,
    )
    delta = result["delta"]
    if delta is None:
        raise RuntimeError("cell_offset fit did not produce a delta tensor.")
    print(f"  fit done: loss {result['initial_loss']:.6f} -> {result['final_loss']:.6f} [{time.time()-t0:.1f}s]", flush=True)
    delta_np = delta.detach().cpu().numpy()

    summary = {
        "config": args.config,
        "set_names": set_names,
        "sample_selection": sample_selection_summary(args.sample_lists),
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
        "fit_by_source": evaluate_by_source(fit_samples, corner_offsets, selected_viewidxs, selected_uv, delta, device, batch=batch),
    }
    if args.heldout_stride > 1:
        # Heldout eval uses ALL samples (fit + heldout) via legacy evaluate_loss,
        # which requires per-sample tensors (x_t, y_t, ...).  When the batch
        # path was used for fitting, these were never created — prepare them now.
        if batch is not None:
            prepare_sample_tensors(samples, selected_viewidxs, model_a, model_b, model_c, device)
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
