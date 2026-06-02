from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import loadmat, savemat

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms.field_diagnostics import _compute_residual_payload
from algorithms.photometric_field_refine import (
    delta_regularizer,
    evaluate_loss,
    list_depth_samples,
    prepare_sample_points,
    prepare_sample_tensors,
    robust_affine_loss,
    select_field_views,
)
from pipelines.run_field_calib import ensure_projected_depths, matlab_cellstr_column
from pipelines.run_photometric_field_refine import resolve_remap_dir
from project_contracts import (
    ROOT as REPO_ROOT,
    checkerboard_set,
    field_asset_paths,
    load_config,
    load_field_calibration,
    matlab_quote,
    resolve_viewidxs,
    validate_center_calib_assets,
    viewidxs_to_uvs,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare corner-stage and photometric-stage block granularity. "
            "Outputs are overwritten in one reusable debug folder."
        )
    )
    parser.add_argument("--config", default="configs.dataset_20251222")
    parser.add_argument("--output-dir", type=Path, default=Path("debug/block_granularity_probe"))
    parser.add_argument("--corner-block-sizes", nargs="+", default=["256x256", "192x192", "128x128"])
    parser.add_argument("--corner-mode", choices=["proxy", "matlab"], default="proxy")
    parser.add_argument("--corner-heldout-mod", type=int, default=5)
    parser.add_argument("--photometric-grids", nargs="+", default=["4x3", "6x4", "8x6"])
    parser.add_argument("--photometric-modes", nargs="+", choices=["constant", "bilinear"], default=["constant"])
    parser.add_argument("--sets", nargs="+", default=["pointboard", "checkerboard"])
    parser.add_argument("--max-samples-per-set", type=int, default=10)
    parser.add_argument("--heldout-stride", type=int, default=5)
    parser.add_argument("--max-views", type=int, default=0)
    parser.add_argument("--base-points-per-sample", type=int, default=3072)
    parser.add_argument("--gradient-percentile", type=float, default=88.0)
    parser.add_argument("--depth-edge-mm", type=float, default=35.0)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--smooth-weight", type=float, default=0.02)
    parser.add_argument("--mag-weight", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--skip-corner", action="store_true")
    parser.add_argument("--skip-photometric", action="store_true")
    return parser


def parse_pair(value: str) -> tuple[int, int]:
    if "x" not in value.lower():
        raise ValueError(f"Expected AxB pair, got {value}")
    left, right = value.lower().split("x", 1)
    return int(left), int(right)


def residual_stats_from_mat(mat_path: Path) -> dict[str, Any]:
    mat = loadmat(str(mat_path))
    payload = _compute_residual_payload(mat)
    raw = np.asarray(payload["global_raw_residuals"], dtype=np.float64)
    corrected = np.asarray(payload["global_residuals"], dtype=np.float64)
    block_fit_sample_count = np.asarray(mat["block_fit_sample_count"], dtype=np.float64)
    fallback = np.asarray(mat["block_fallback_mask"], dtype=bool)
    return {
        "mat_path": str(mat_path),
        "block_grid": [int(mat["fielda"].shape[0]), int(mat["fielda"].shape[1])],
        "block_count": int(np.prod(mat["fielda"].shape)),
        "fit_sample_count_min": int(np.nanmin(block_fit_sample_count)),
        "fit_sample_count_median": float(np.nanmedian(block_fit_sample_count)),
        "fallback_blocks": int(np.sum(fallback)),
        "raw_rms": float(np.sqrt(np.nanmean(raw * raw))),
        "corrected_rms": float(np.sqrt(np.nanmean(corrected * corrected))),
        "raw_abs_p95": float(np.nanpercentile(np.abs(raw), 95)),
        "corrected_abs_p95": float(np.nanpercentile(np.abs(corrected), 95)),
    }


def evaluate_corner_proxy(
    mat: dict[str, Any],
    field: dict[str, Any],
    block_hw: tuple[int, int],
    heldout_mod: int,
) -> dict[str, Any]:
    impts = np.asarray(mat["impts2d_valid"], dtype=np.float64)
    depths = np.asarray(mat["depths_valid"], dtype=np.float64).reshape(-1)
    disparitys = np.asarray(mat["disparitys"], dtype=np.float64)
    uv_offsets = np.asarray(mat["uv_offsets"], dtype=np.float64)
    image_size = np.asarray(mat["image_size"]).reshape(-1)
    center_local = int(np.where(np.all(uv_offsets == 0, axis=1))[0][0])
    non_center = np.where(np.any(uv_offsets != 0, axis=1))[0]
    height, width = int(image_size[0]), int(image_size[1])
    block_h, block_w = int(block_hw[0]), int(block_hw[1])
    nx = int(np.ceil(width / block_w))
    ny = int(np.ceil(height / block_h))
    fielda, fieldb, fieldc = expand_field_params_to_grid(field, nx, ny)

    x = impts[:, 0, center_local]
    y = impts[:, 1, center_local]
    cx = np.clip((x / block_w).astype(np.int64), 0, nx - 1)
    cy = np.clip((y / block_h).astype(np.int64), 0, ny - 1)
    valid = np.isfinite(depths) & np.isfinite(x) & np.isfinite(y)
    point_ids = np.arange(len(depths))
    heldout_mod = max(2, int(heldout_mod))
    train_point = valid & ((point_ids % heldout_mod) != 0)
    heldout_point = valid & ((point_ids % heldout_mod) == 0)

    offsets = np.zeros((nx, ny, len(uv_offsets), 2), dtype=np.float64)
    fallback = np.zeros((nx, ny, len(non_center)), dtype=bool)
    for ix in range(nx):
        for iy in range(ny):
            points = np.where(train_point & (cx == ix) & (cy == iy))[0]
            if points.size == 0:
                fallback[ix, iy, :] = True
                continue
            pred = fielda[ix, iy] / (depths[points] + fieldb[ix, iy]) + fieldc[ix, iy]
            for view_pos, local_view in enumerate(non_center):
                uv_v, uv_u = uv_offsets[local_view]
                raw = disparitys[local_view, points, :]
                ideal = np.column_stack([pred * uv_u, pred * uv_v])
                ok = np.all(np.isfinite(raw), axis=1)
                if int(ok.sum()) < 4:
                    fallback[ix, iy, view_pos] = True
                    continue
                offsets[ix, iy, local_view, :] = np.median(ideal[ok] - raw[ok], axis=0)

    def collect(mask: np.ndarray) -> dict[str, float | int]:
        raw_values: list[float] = []
        corrected_values: list[float] = []
        for point_idx in np.where(mask)[0]:
            ix = int(cx[point_idx])
            iy = int(cy[point_idx])
            depth = float(depths[point_idx])
            pred = float(fielda[ix, iy] / (depth + fieldb[ix, iy]) + fieldc[ix, iy])
            for local_view in non_center:
                uv_v, uv_u = uv_offsets[local_view]
                uv_len = float(np.hypot(uv_v, uv_u))
                if uv_len <= 0:
                    continue
                raw = disparitys[local_view, point_idx, :]
                if not np.all(np.isfinite(raw)):
                    continue
                corrected = raw + offsets[ix, iy, local_view, :]
                raw_norm = (raw[0] * (uv_u / uv_len) + raw[1] * (uv_v / uv_len)) / uv_len
                corrected_norm = (
                    corrected[0] * (uv_u / uv_len) + corrected[1] * (uv_v / uv_len)
                ) / uv_len
                raw_values.append(float(raw_norm - pred))
                corrected_values.append(float(corrected_norm - pred))
        raw_arr = np.asarray(raw_values, dtype=np.float64)
        corrected_arr = np.asarray(corrected_values, dtype=np.float64)
        return {
            "obs": int(corrected_arr.size),
            "raw_rms": float(np.sqrt(np.nanmean(raw_arr * raw_arr))),
            "corrected_rms": float(np.sqrt(np.nanmean(corrected_arr * corrected_arr))),
            "raw_abs_p95": float(np.nanpercentile(np.abs(raw_arr), 95)),
            "corrected_abs_p95": float(np.nanpercentile(np.abs(corrected_arr), 95)),
            "improvement_fraction": float(
                (np.sqrt(np.nanmean(raw_arr * raw_arr)) - np.sqrt(np.nanmean(corrected_arr * corrected_arr)))
                / max(np.sqrt(np.nanmean(raw_arr * raw_arr)), 1e-9)
            ),
        }

    return {
        "candidate": f"{block_h}x{block_w}",
        "block_size_hw": [block_h, block_w],
        "block_grid": [int(nx), int(ny)],
        "block_count": int(nx * ny),
        "mode": "proxy_refit_offsets_on_existing_corner_disparities",
        "train_points": int(np.sum(train_point)),
        "heldout_points": int(np.sum(heldout_point)),
        "fallback_cell_view_count": int(np.sum(fallback)),
        "fit": collect(train_point),
        "heldout": collect(heldout_point),
    }


def run_corner_candidate(config: dict[str, Any], block_hw: tuple[int, int], output_dir: Path) -> dict[str, Any]:
    center_assets = validate_center_calib_assets(config)
    field_assets = field_asset_paths(config)
    checkerboard_cfg = config["checkerboard"]
    preprocess_cfg = config["preprocess"]
    nnum = int(preprocess_cfg["Nnum"])
    preprocess_viewidxs = resolve_viewidxs(checkerboard_cfg["view_spec"], nnum)
    field_viewidxs = resolve_viewidxs(checkerboard_cfg["field_view_spec"], nnum)
    source_dirs: list[str] = []
    for name in checkerboard_cfg["field_calib_sources"]:
        dataset = checkerboard_set(config, name)
        ensure_projected_depths(
            dataset["preprocess_dir"],
            center_assets["calibration_mat"],
            int(preprocess_cfg["crop_w"]),
            int(preprocess_cfg["crop_h"]),
        )
        source_dirs.append(str(dataset["preprocess_dir"]))

    tag = f"{block_hw[0]}x{block_hw[1]}"
    mat_path = output_dir / f"_corner_{tag}.mat"
    stage_path = output_dir / f"_corner_{tag}_stage.mat"
    stage_config = {
        "rootpaths": matlab_cellstr_column(source_dirs),
        "savename": str(mat_path),
        "squareSize": checkerboard_cfg["square_size"],
        "gridSize": checkerboard_cfg["grid_size"],
        "viewGridSize": checkerboard_cfg["view_grid_size"],
        "centeruv": checkerboard_cfg["center_uv"],
        "preprocessViewidxs": np.asarray(preprocess_viewidxs, dtype=np.int64) + 1,
        "fieldViewidxs": np.asarray(field_viewidxs, dtype=np.int64) + 1,
        "fieldUvs": viewidxs_to_uvs(field_viewidxs, nnum),
        "blockSize": np.asarray([block_hw[0], block_hw[1]], dtype=np.int64),
        "depthMin": checkerboard_cfg.get("depth_min", 1000),
        "depthMax": checkerboard_cfg.get("depth_max", 2600),
        "showFigures": 0,
        "saveFigures": 0,
        "diagnosticsDir": str(output_dir),
    }
    savemat(str(stage_path), stage_config)
    expr = (
        f"addpath('{matlab_quote(REPO_ROOT / 'algorithms' / 'field_calib_matlab')}'); "
        f"run_field_calibration('{matlab_quote(stage_path)}');"
    )
    try:
        subprocess.run(["matlab", "-batch", expr], check=True)
        stats = residual_stats_from_mat(mat_path)
        stats["block_size_hw"] = [int(block_hw[0]), int(block_hw[1])]
        stats["candidate"] = tag
        stats["source_field_mat"] = str(field_assets["calibration_mat"])
        return stats
    finally:
        for path in (mat_path, stage_path):
            try:
                path.unlink()
            except FileNotFoundError:
                pass


def expand_field_params_to_grid(field: dict[str, Any], nx: int, ny: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    base_a = np.asarray(field["fielda"], dtype=np.float32)
    base_b = np.asarray(field["fieldb"], dtype=np.float32)
    base_c = np.asarray(field["fieldc"], dtype=np.float32)
    base_nx, base_ny = base_a.shape
    out_a = np.empty((nx, ny), dtype=np.float32)
    out_b = np.empty((nx, ny), dtype=np.float32)
    out_c = np.empty((nx, ny), dtype=np.float32)
    for cx in range(nx):
        bx = min(int(((cx + 0.5) / nx) * base_nx), base_nx - 1)
        for cy in range(ny):
            by = min(int(((cy + 0.5) / ny) * base_ny), base_ny - 1)
            out_a[cx, cy] = base_a[bx, by]
            out_b[cx, cy] = base_b[bx, by]
            out_c[cx, cy] = base_c[bx, by]
    return out_a, out_b, out_c


def load_photometric_samples(
    config: dict[str, Any],
    set_names: list[str],
    nx: int,
    ny: int,
    nnum: int,
    max_samples_per_set: int,
    heldout_stride: int,
    points_per_cell: int,
    gradient_percentile: float,
    depth_edge_mm: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    samples: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for set_name in set_names:
        source_samples = list_depth_samples(resolve_remap_dir(config, set_name), max_samples_per_set, stack_postfix=".tif")
        for source_pos, (name, stack_path, depth_path) in enumerate(source_samples):
            sample = prepare_sample_points(
                stack_path,
                depth_path,
                set_name,
                name,
                nnum,
                nx,
                ny,
                points_per_cell,
                gradient_percentile,
                depth_edge_mm,
                rng,
            )
            if sample is None:
                continue
            sample["image_split"] = (
                "heldout" if heldout_stride > 1 and (source_pos + 1) % heldout_stride == 0 else "fit"
            )
            samples.append(sample)
            records.append(
                {
                    "set": set_name,
                    "name": name,
                    "image_split": sample["image_split"],
                    "points": int(len(sample["x"])),
                    "points_per_cell": int(points_per_cell),
                }
            )
    if not samples:
        raise RuntimeError("No usable photometric samples.")
    return samples, records


def evaluate_subset(
    samples: list[dict[str, Any]],
    delta: torch.Tensor,
    selected_viewidxs: np.ndarray,
    selected_uv: np.ndarray,
    device: torch.device,
    mode: str,
) -> dict[str, float | int]:
    baseline = torch.zeros_like(delta)
    with torch.no_grad():
        base, base_obs = evaluate_photometric_loss(samples, baseline, selected_viewidxs, selected_uv, "all", device, mode)
        final, final_obs = evaluate_photometric_loss(samples, delta, selected_viewidxs, selected_uv, "all", device, mode)
    base_float = float(base.detach().cpu())
    final_float = float(final.detach().cpu())
    return {
        "sample_count": int(len(samples)),
        "initial_loss": base_float,
        "final_loss": final_float,
        "obs": int(final_obs or base_obs),
        "improvement_fraction": float((base_float - final_float) / max(base_float, 1e-9)),
    }


def _sample_delta(delta: torch.Tensor, view_pos: int, x: torch.Tensor, y: torch.Tensor, width: int, height: int, mode: str) -> torch.Tensor:
    if mode == "constant":
        raise RuntimeError("constant mode must index delta by cell ids.")
    if mode != "bilinear":
        raise ValueError(f"Unsupported photometric mode: {mode}")
    ctrl = delta[view_pos].permute(2, 0, 1).unsqueeze(0)
    dense = F.interpolate(ctrl, size=(height, width), mode="bilinear", align_corners=False)
    grid = torch.stack(
        (2.0 * x / (width - 1) - 1.0, 2.0 * y / (height - 1) - 1.0),
        dim=-1,
    ).view(1, 1, -1, 2)
    return F.grid_sample(dense, grid, mode="bilinear", padding_mode="border", align_corners=True).view(2, -1).t()


def evaluate_photometric_loss(
    samples: list[dict[str, Any]],
    delta: torch.Tensor,
    selected_viewidxs: np.ndarray,
    selected_uv: np.ndarray,
    split: str,
    device: torch.device,
    mode: str,
) -> tuple[torch.Tensor, int]:
    if mode == "constant":
        return evaluate_loss(samples, delta, selected_viewidxs, selected_uv, split, device)
    losses: list[torch.Tensor] = []
    point_total = 0
    if split not in {"train", "val", "all"}:
        raise ValueError(f"Unsupported split: {split}")
    use_train = split == "train"
    for sample in samples:
        if split == "all":
            split_mask = torch.ones_like(sample["train_t"], dtype=torch.bool)
        else:
            split_mask = sample["train_t"] if use_train else sample["val_t"]
        if int(split_mask.sum()) < 64:
            continue
        x = sample["x_t"][split_mask]
        y = sample["y_t"][split_mask]
        z = sample["z_t"][split_mask]
        ref = sample["ref_t"][split_mask]
        a = sample["fielda_t"][split_mask]
        b = sample["fieldb_t"][split_mask]
        c = sample["fieldc_t"][split_mask]
        stack = sample["stack_t"]
        _, height, width = stack.shape
        pred = a / (z + b) + c
        for view_pos, _viewidx in enumerate(selected_viewidxs):
            uv_v = float(selected_uv[view_pos, 0])
            uv_u = float(selected_uv[view_pos, 1])
            dxy = _sample_delta(delta, view_pos, x, y, width, height, mode)
            wx = x + pred * uv_u + dxy[:, 0]
            wy = y + pred * uv_v + dxy[:, 1]
            ok = (wx >= 1.0) & (wx <= width - 2.0) & (wy >= 1.0) & (wy <= height - 2.0)
            if int(ok.sum()) < 64:
                continue
            grid = torch.stack(
                (2.0 * wx[ok] / (width - 1) - 1.0, 2.0 * wy[ok] / (height - 1) - 1.0),
                dim=-1,
            ).view(1, 1, -1, 2)
            sampled = F.grid_sample(
                stack[view_pos].view(1, 1, height, width),
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).view(-1)
            losses.append(robust_affine_loss(sampled, ref[ok]))
            point_total += int(ok.sum())
    if not losses:
        return torch.tensor(float("nan"), device=device), 0
    return torch.stack(losses).mean(), point_total


def fit_photometric_offsets(
    samples: list[dict[str, Any]],
    selected_viewidxs: np.ndarray,
    selected_uv: np.ndarray,
    ny: int,
    nx: int,
    iterations: int,
    lr: float,
    smooth_weight: float,
    mag_weight: float,
    device: torch.device,
    mode: str,
) -> dict[str, Any]:
    delta = torch.zeros((len(selected_viewidxs), ny, nx, 2), dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    with torch.no_grad():
        base_train, train_obs = evaluate_photometric_loss(samples, delta, selected_viewidxs, selected_uv, "train", device, mode)
        base_val, val_obs = evaluate_photometric_loss(samples, delta, selected_viewidxs, selected_uv, "val", device, mode)
    history = [{"iter": 0, "train": float(base_train.detach().cpu()), "val": float(base_val.detach().cpu())}]
    best_val = history[0]["val"]
    best_iter = 0
    best_delta = delta.detach().clone()
    for it in range(1, iterations + 1):
        opt.zero_grad()
        train_loss, _ = evaluate_photometric_loss(samples, delta, selected_viewidxs, selected_uv, "train", device, mode)
        loss = train_loss + delta_regularizer(delta, smooth_weight, mag_weight)
        loss.backward()
        opt.step()
        with torch.no_grad():
            delta.clamp_(-2.0, 2.0)
        if it == iterations or it % max(1, iterations // 10) == 0:
            with torch.no_grad():
                val_loss, _ = evaluate_photometric_loss(samples, delta, selected_viewidxs, selected_uv, "val", device, mode)
            val_float = float(val_loss.detach().cpu())
            if val_float < best_val:
                best_val = val_float
                best_iter = it
                best_delta = delta.detach().clone()
            history.append({"iter": it, "train": float(train_loss.detach().cpu()), "val": val_float})
            print(f"{mode}_offset iter={it:04d} train={history[-1]['train']:.6f} val={history[-1]['val']:.6f}")
    with torch.no_grad():
        delta.copy_(best_delta)
        final_train, _ = evaluate_photometric_loss(samples, delta, selected_viewidxs, selected_uv, "train", device, mode)
        final_val, _ = evaluate_photometric_loss(samples, delta, selected_viewidxs, selected_uv, "val", device, mode)
    return {
        "delta": delta,
        "history": history,
        "best_iter": int(best_iter),
        "train_obs": int(train_obs),
        "held_out_obs": int(val_obs),
        "initial_train": history[0]["train"],
        "initial_held_out": history[0]["val"],
        "final_train": float(final_train.detach().cpu()),
        "final_held_out": float(final_val.detach().cpu()),
    }


def run_photometric_candidate(
    config: dict[str, Any],
    field: dict[str, Any],
    grid_xy: tuple[int, int],
    args: argparse.Namespace,
    device: torch.device,
    mode: str,
) -> dict[str, Any]:
    nx, ny = grid_xy
    nnum = int(config["preprocess"]["Nnum"])
    selected_local, selected_viewidxs, selected_uv = select_field_views(field, nnum, int(args.max_views))
    points_per_cell = max(24, int(round(int(args.base_points_per_sample) / float(nx * ny))))
    samples, sample_records = load_photometric_samples(
        config,
        args.sets,
        nx,
        ny,
        nnum,
        int(args.max_samples_per_set),
        int(args.heldout_stride),
        points_per_cell,
        float(args.gradient_percentile),
        float(args.depth_edge_mm),
        int(args.seed),
    )
    fielda, fieldb, fieldc = expand_field_params_to_grid(field, nx, ny)
    prepare_sample_tensors(samples, selected_viewidxs, fielda, fieldb, fieldc, device)
    fit_samples = [sample for sample in samples if sample["image_split"] == "fit"]
    heldout_samples = [sample for sample in samples if sample["image_split"] == "heldout"]
    result = fit_photometric_offsets(
        fit_samples,
        selected_viewidxs,
        selected_uv,
        ny,
        nx,
        int(args.iterations),
        float(args.lr),
        float(args.smooth_weight),
        float(args.mag_weight),
        device,
        mode,
    )
    delta = result["delta"]
    delta_np = delta.detach().cpu().numpy()
    return {
        "candidate": f"{nx}x{ny}",
        "mode": mode,
        "grid_xy": [int(nx), int(ny)],
        "block_count": int(nx * ny),
        "points_per_cell": int(points_per_cell),
        "sample_records": sample_records,
        "fit": evaluate_subset(fit_samples, delta, selected_viewidxs, selected_uv, device, mode),
        "image_heldout": evaluate_subset(heldout_samples, delta, selected_viewidxs, selected_uv, device, mode)
        if heldout_samples
        else None,
        "train_val_points": {
            "initial_train": float(result["initial_train"]),
            "final_train": float(result["final_train"]),
            "initial_val": float(result["initial_held_out"]),
            "final_val": float(result["final_held_out"]),
            "best_iter": int(result["best_iter"]),
        },
        "delta_norm_px": {
            "mean": float(np.mean(np.linalg.norm(delta_np, axis=-1))),
            "p95": float(np.percentile(np.linalg.norm(delta_np, axis=-1), 95)),
            "max": float(np.max(np.linalg.norm(delta_np, axis=-1))),
        },
        "selected_view_count": int(len(selected_viewidxs)),
    }


def save_corner_plot(results: list[dict[str, Any]], output_dir: Path) -> None:
    if not results:
        return
    x = np.asarray([item["block_count"] for item in results], dtype=np.float64)
    labels = [item["candidate"] for item in results]
    raw_rms = [item.get("raw_rms", item.get("heldout", item.get("fit", {})).get("raw_rms")) for item in results]
    corrected_rms = [
        item.get("corrected_rms", item.get("heldout", item.get("fit", {})).get("corrected_rms")) for item in results
    ]
    corrected_p95 = [
        item.get("corrected_abs_p95", item.get("heldout", item.get("fit", {})).get("corrected_abs_p95"))
        for item in results
    ]
    fallback_counts = [item.get("fallback_blocks", item.get("fallback_cell_view_count", 0)) for item in results]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].plot(x, raw_rms, "o-", label="raw")
    axes[0].plot(x, corrected_rms, "o-", label="corner corrected")
    axes[0].set_title("Corner field residual RMS")
    axes[0].set_xlabel("block count")
    axes[0].set_ylabel("norm disparity residual")
    axes[0].set_xticks(x, labels)
    axes[0].legend()
    axes[1].plot(x, corrected_p95, "o-", label="corrected p95")
    axes[1].bar(x, fallback_counts, alpha=0.25, width=max(1.0, np.diff(x).min() * 0.45 if len(x) > 1 else 1.0), label="fallback")
    axes[1].set_title("Tail residual and fallback")
    axes[1].set_xlabel("block count")
    axes[1].set_ylabel("p95 / fallback blocks")
    axes[1].set_xticks(x, labels)
    axes[1].legend()
    fig.savefig(output_dir / "corner_block_metrics.png", dpi=180)
    plt.close(fig)


def save_photometric_plot(results: list[dict[str, Any]], output_dir: Path) -> None:
    if not results:
        return
    x = np.arange(len(results))
    labels = [f"{item.get('mode', 'constant')}\n{item['candidate']}" for item in results]
    heldout_initial = [
        item["image_heldout"]["initial_loss"] if item["image_heldout"] is not None else np.nan for item in results
    ]
    heldout_final = [
        item["image_heldout"]["final_loss"] if item["image_heldout"] is not None else np.nan for item in results
    ]
    improvement = [
        100.0 * item["image_heldout"]["improvement_fraction"] if item["image_heldout"] is not None else np.nan
        for item in results
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    width = 0.36
    axes[0].bar(x - width / 2, heldout_initial, width, label="initial")
    axes[0].bar(x + width / 2, heldout_final, width, label="final")
    axes[0].set_title("Photometric image-heldout loss")
    axes[0].set_xlabel("offset grid")
    axes[0].set_ylabel("robust affine loss")
    axes[0].set_xticks(x, labels)
    axes[0].legend()
    axes[1].plot(x, improvement, "o-", label="heldout improvement %")
    axes[1].plot(x, [item["delta_norm_px"]["p95"] for item in results], "o-", label="delta p95 px")
    axes[1].set_title("Generalization and offset magnitude")
    axes[1].set_xlabel("offset grid")
    axes[1].set_xticks(x, labels)
    axes[1].legend()
    fig.savefig(output_dir / "photometric_block_metrics.png", dpi=180)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    summary: dict[str, Any] = {
        "config": args.config,
        "output_dir": str(output_dir),
        "corner": [],
        "photometric": [],
    }

    if not args.skip_corner:
        field = load_field_calibration(config)
        field_mat = loadmat(str(field_asset_paths(config)["calibration_mat"]))
        summary["corner_mode"] = args.corner_mode
        for value in args.corner_block_sizes:
            block_hw = parse_pair(value)
            print(f"corner candidate block_size_hw={block_hw} mode={args.corner_mode}")
            if args.corner_mode == "proxy":
                summary["corner"].append(evaluate_corner_proxy(field_mat, field, block_hw, int(args.corner_heldout_mod)))
            else:
                summary["corner"].append(run_corner_candidate(config, block_hw, output_dir))
        save_corner_plot(summary["corner"], output_dir)

    if not args.skip_photometric:
        field = load_field_calibration(config)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        summary["photometric_device"] = str(device)
        for value in args.photometric_grids:
            grid_xy = parse_pair(value)
            for mode in args.photometric_modes:
                print(f"photometric candidate grid_xy={grid_xy} mode={mode}")
                summary["photometric"].append(run_photometric_candidate(config, field, grid_xy, args, device, mode))
        save_photometric_plot(summary["photometric"], output_dir)

    summary["artifacts"] = [
        "summary.json",
        "corner_block_metrics.png" if summary["corner"] else None,
        "photometric_block_metrics.png" if summary["photometric"] else None,
    ]
    summary["artifacts"] = [item for item in summary["artifacts"] if item is not None]
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
