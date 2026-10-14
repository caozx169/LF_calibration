from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile as tif
import torch
import torch.nn.functional as F
from scipy.io import loadmat, savemat

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
POINTBOARD_ARCHIVE = ROOT / "archive" / "pointboard_probe"
if str(POINTBOARD_ARCHIVE) not in sys.path:
    sys.path.insert(0, str(POINTBOARD_ARCHIVE))

from configs.contracts import checkerboard_set, load_config, load_field_calibration, real_set

_pointboard_module_path = POINTBOARD_ARCHIVE / "pointboard_probe__pointboard_disparity_validation.py"
_pointboard_detection_path = POINTBOARD_ARCHIVE / "pointboard_probe__pointboard_detection_probe.py"
_pointboard_detection_spec = importlib.util.spec_from_file_location("pointboard_detection_probe", _pointboard_detection_path)
if _pointboard_detection_spec is None or _pointboard_detection_spec.loader is None:
    raise ImportError(f"Unable to load {_pointboard_detection_path}")
_pointboard_detection_module = importlib.util.module_from_spec(_pointboard_detection_spec)
sys.modules["pointboard_detection_probe"] = _pointboard_detection_module
_pointboard_detection_spec.loader.exec_module(_pointboard_detection_module)
_pointboard_spec = importlib.util.spec_from_file_location("archived_pointboard_disparity_validation", _pointboard_module_path)
if _pointboard_spec is None or _pointboard_spec.loader is None:
    raise ImportError(f"Unable to load {_pointboard_module_path}")
_pointboard_module = importlib.util.module_from_spec(_pointboard_spec)
sys.modules["archived_pointboard_disparity_validation"] = _pointboard_module
_pointboard_spec.loader.exec_module(_pointboard_module)
compute_norm_disparity = _pointboard_module.compute_norm_disparity
detect_view_points = _pointboard_module.detect_view_points
match_points = _pointboard_module.match_points
sample_depth = _pointboard_module.sample_depth


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prototype structured-light-depth-driven photometric warp residual fitting. "
            "All outputs are overwritten in one reusable debug folder."
        )
    )
    parser.add_argument("--config", default="configs.dataset_20251222")
    parser.add_argument("--output-dir", type=Path, default=Path("debug/photometric_warp_probe"))
    parser.add_argument("--sets", nargs="+", default=["pointboard", "checkerboard"])
    parser.add_argument("--max-samples-per-set", type=int, default=2)
    parser.add_argument("--sample-offset", type=int, default=0)
    parser.add_argument("--holdout-sample-offset", type=int, default=0)
    parser.add_argument("--holdout-samples", type=int, default=0)
    parser.add_argument("--max-views", type=int, default=16)
    parser.add_argument("--points-per-cell", type=int, default=384)
    parser.add_argument("--gradient-percentile", type=float, default=88.0)
    parser.add_argument("--depth-edge-mm", type=float, default=35.0)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--attribution-iterations", type=int, default=None)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--smooth-weight", type=float, default=0.02)
    parser.add_argument("--mag-weight", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=13)
    return parser


def remap_dir_for_set(config: dict[str, Any], set_name: str) -> Path:
    if set_name == "pointboard":
        return real_set(config, "pointboard")["output_dir"]
    if set_name in {"checkerboard", "checkboard"}:
        return checkerboard_set(config, "checkerboard")["preprocess_dir"]
    raise KeyError(f"Unsupported probe set: {set_name}")


def list_samples(remap_dir: Path, max_count: int, sample_offset: int = 0) -> list[tuple[str, Path, Path]]:
    samples: list[tuple[str, Path, Path]] = []
    for z_path in sorted(remap_dir.glob("*_z_proj.tif"))[max(0, sample_offset):]:
        name = z_path.name.replace("_z_proj.tif", "")
        stack_path = remap_dir / f"{name}_interp.tif"
        if not stack_path.exists():
            stack_path = remap_dir / f"{name}.tif"
        if stack_path.exists():
            samples.append((name, stack_path, z_path))
        if len(samples) >= max_count:
            break
    return samples


def load_tracking_sample(stack_path: Path, depth_path: Path, set_name: str, sample_name: str) -> dict[str, Any]:
    stack = tif.imread(str(stack_path)).astype(np.float32)
    if stack.max() > 2.0:
        stack /= 255.0
    depth = tif.imread(str(depth_path)).astype(np.float32)
    return {
        "set": set_name,
        "name": sample_name,
        "stack_path": str(stack_path),
        "depth_path": str(depth_path),
        "stack": stack,
        "depth": depth,
        "height": int(stack.shape[1]),
        "width": int(stack.shape[2]),
    }


def select_field_views(field_data: dict[str, Any], nnum: int, max_views: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    viewidxs = np.asarray(field_data["viewidxs"], dtype=np.int64).reshape(-1)
    uv_offsets = np.asarray(field_data["uv_offsets"], dtype=np.float32)
    center_viewidx = (nnum // 2) * nnum + nnum // 2
    local = np.where(viewidxs != center_viewidx)[0]
    if max_views > 0 and len(local) > max_views:
        radii = np.linalg.norm(uv_offsets[local], axis=1)
        order = np.lexsort((local, radii))
        local = local[order]
        pick = np.linspace(0, len(local) - 1, max_views).round().astype(int)
        local = np.sort(local[pick])
    return local, viewidxs[local], uv_offsets[local]


def safe_gradient_mask(center: np.ndarray, depth: np.ndarray, percentile: float, depth_edge_mm: float) -> np.ndarray:
    gy, gx = np.gradient(center.astype(np.float32))
    grad = np.hypot(gx, gy)
    valid_depth = np.isfinite(depth) & (depth > 0)
    if np.any(valid_depth):
        zy, zx = np.gradient(np.where(valid_depth, depth, np.nanmedian(depth[valid_depth])))
        depth_edge = np.hypot(zx, zy)
        valid_depth &= depth_edge < depth_edge_mm
    valid_intensity = (center > 5.0 / 255.0) & (center < 250.0 / 255.0)
    if np.any(valid_depth & valid_intensity):
        threshold = np.percentile(grad[valid_depth & valid_intensity], percentile)
    else:
        threshold = np.percentile(grad, percentile)
    return valid_depth & valid_intensity & (grad >= threshold)


def prepare_sample_points(
    stack_path: Path,
    depth_path: Path,
    set_name: str,
    sample_name: str,
    nnum: int,
    nx: int,
    ny: int,
    points_per_cell: int,
    grad_percentile: float,
    depth_edge_mm: float,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    stack = tif.imread(str(stack_path)).astype(np.float32)
    if stack.ndim != 3:
        raise ValueError(f"Expected a view stack with shape (V,H,W): {stack_path}, got {stack.shape}")
    if stack.max() > 2.0:
        stack /= 255.0
    depth = tif.imread(str(depth_path)).astype(np.float32)
    center_viewidx = (nnum // 2) * nnum + nnum // 2
    center = stack[center_viewidx]
    height, width = center.shape
    mask = safe_gradient_mask(center, depth, grad_percentile, depth_edge_mm)

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    zs: list[np.ndarray] = []
    refs: list[np.ndarray] = []
    cell_xs: list[np.ndarray] = []
    cell_ys: list[np.ndarray] = []
    splits: list[np.ndarray] = []
    cell_counts: list[list[int]] = []
    margin = 6
    for cy in range(ny):
        y0 = int(round(cy * height / ny))
        y1 = int(round((cy + 1) * height / ny))
        for cx in range(nx):
            x0 = int(round(cx * width / nx))
            x1 = int(round((cx + 1) * width / nx))
            local = mask[max(y0, margin) : max(y1 - margin, y0), max(x0, margin) : max(x1 - margin, x0)]
            yy, xx = np.where(local)
            if len(xx) == 0:
                cell_counts.append([cx, cy, 0])
                continue
            yy = yy + max(y0, margin)
            xx = xx + max(x0, margin)
            count = min(points_per_cell, len(xx))
            pick = rng.choice(len(xx), size=count, replace=False)
            yy = yy[pick]
            xx = xx[pick]
            split = rng.random(count) < 0.7
            xs.append(xx.astype(np.float32))
            ys.append(yy.astype(np.float32))
            zs.append(depth[yy, xx].astype(np.float32))
            refs.append(center[yy, xx].astype(np.float32))
            cell_xs.append(np.full(count, cx, dtype=np.int64))
            cell_ys.append(np.full(count, cy, dtype=np.int64))
            splits.append(split.astype(bool))
            cell_counts.append([cx, cy, int(count)])
    if not xs:
        return None
    return {
        "set": set_name,
        "name": sample_name,
        "stack_path": str(stack_path),
        "depth_path": str(depth_path),
        "stack": stack,
        "depth": depth,
        "height": height,
        "width": width,
        "x": np.concatenate(xs),
        "y": np.concatenate(ys),
        "z": np.concatenate(zs),
        "ref": np.concatenate(refs),
        "cell_x": np.concatenate(cell_xs),
        "cell_y": np.concatenate(cell_ys),
        "train": np.concatenate(splits),
        "cell_counts": cell_counts,
    }


def robust_affine_loss(sampled: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    sampled_mean = sampled.mean()
    ref_mean = ref.mean()
    ref_centered = ref - ref_mean
    sampled_centered = sampled - sampled_mean
    alpha = (sampled_centered * ref_centered).mean() / (ref_centered.square().mean() + 1e-5)
    beta = sampled_mean - alpha * ref_mean
    residual = sampled - (alpha * ref + beta)
    return torch.sqrt(residual.square() + 1e-4).mean()


def delta_regularizer(delta: torch.Tensor, smooth_weight: float, mag_weight: float) -> torch.Tensor:
    reg = mag_weight * delta.square().mean()
    if delta.shape[1] > 1:
        reg = reg + smooth_weight * (delta[:, 1:, :, :] - delta[:, :-1, :, :]).square().mean()
    if delta.shape[2] > 1:
        reg = reg + smooth_weight * (delta[:, :, 1:, :] - delta[:, :, :-1, :]).square().mean()
    return reg


def model_regularizer(
    delta: torch.Tensor | None,
    depth_shift: torch.Tensor | None,
    smooth_weight: float,
    mag_weight: float,
) -> torch.Tensor:
    terms: list[torch.Tensor] = []
    if delta is not None:
        terms.append(delta_regularizer(delta, smooth_weight, mag_weight))
    if depth_shift is not None:
        terms.append(delta_regularizer(depth_shift.unsqueeze(0), smooth_weight, mag_weight))
    if not terms:
        raise ValueError("At least one parameter tensor is required for regularization.")
    return torch.stack(terms).sum()


def evaluate_loss(
    samples: list[dict[str, Any]],
    delta: torch.Tensor | None,
    depth_shift: torch.Tensor | None,
    selected_local: np.ndarray,
    selected_viewidxs: np.ndarray,
    selected_uv: np.ndarray,
    fielda: np.ndarray,
    fieldb: np.ndarray,
    fieldc: np.ndarray,
    split: str,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    losses: list[torch.Tensor] = []
    point_total = 0
    use_train = split == "train"
    for sample in samples:
        x_all = sample["x_t"]
        y_all = sample["y_t"]
        z_all = sample["z_t"]
        ref_all = sample["ref_t"]
        cx_all = sample["cell_x_t"]
        cy_all = sample["cell_y_t"]
        split_mask = sample["train_t"] if use_train else sample["val_t"]
        if int(split_mask.sum()) < 64:
            continue
        x = x_all[split_mask]
        y = y_all[split_mask]
        z = z_all[split_mask]
        ref = ref_all[split_mask]
        cx = cx_all[split_mask]
        cy = cy_all[split_mask]
        stack = sample["stack_t"]
        _, height, width = stack.shape
        if depth_shift is None:
            z = z_all[split_mask]
        else:
            depth_delta = depth_shift[cy, cx, :]
            zx = x + depth_delta[:, 0]
            zy = y + depth_delta[:, 1]
            depth_ok = (zx >= 1.0) & (zx <= width - 2.0) & (zy >= 1.0) & (zy <= height - 2.0)
            grid_z = torch.stack(
                (2.0 * zx.clamp(0, width - 1) / (width - 1) - 1.0, 2.0 * zy.clamp(0, height - 1) / (height - 1) - 1.0),
                dim=-1,
            ).view(1, 1, -1, 2)
            z = F.grid_sample(sample["depth_t"], grid_z, mode="bilinear", padding_mode="border", align_corners=True).view(-1)
            depth_ok = depth_ok & torch.isfinite(z) & (z > 0.0)
        for view_pos, viewidx in enumerate(selected_viewidxs):
            uv_v = float(selected_uv[view_pos, 0])
            uv_u = float(selected_uv[view_pos, 1])
            a = sample["fielda_t"][split_mask]
            b = sample["fieldb_t"][split_mask]
            c = sample["fieldc_t"][split_mask]
            pred = a / (z + b) + c
            if delta is None:
                dxy = torch.zeros((len(x), 2), dtype=torch.float32, device=device)
            else:
                dy_idx = cy if delta.shape[1] > 1 else torch.zeros_like(cy)
                dx_idx = cx if delta.shape[2] > 1 else torch.zeros_like(cx)
                dxy = delta[view_pos, dy_idx, dx_idx, :]
            wx = x + pred * uv_u + dxy[:, 0]
            wy = y + pred * uv_v + dxy[:, 1]
            ok = (wx >= 1.0) & (wx <= width - 2.0) & (wy >= 1.0) & (wy <= height - 2.0)
            if depth_shift is not None:
                ok = ok & depth_ok
            if int(ok.sum()) < 64:
                continue
            grid = torch.stack(
                (2.0 * wx[ok] / (width - 1) - 1.0, 2.0 * wy[ok] / (height - 1) - 1.0),
                dim=-1,
            ).view(1, 1, -1, 2)
            img = stack[view_pos].view(1, 1, height, width)
            sampled = F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True).view(-1)
            losses.append(robust_affine_loss(sampled, ref[ok]))
            point_total += int(ok.sum())
    if not losses:
        return torch.tensor(float("nan"), device=device), 0
    return torch.stack(losses).mean(), point_total


def init_model_params(
    mode: str,
    num_views: int,
    ny: int,
    nx: int,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None, list[torch.Tensor]]:
    delta: torch.Tensor | None = None
    depth_shift: torch.Tensor | None = None
    if mode == "baseline":
        return None, None, []
    if mode == "view_offset":
        delta = torch.zeros((num_views, 1, 1, 2), dtype=torch.float32, device=device, requires_grad=True)
    elif mode == "depth_projection_shift":
        depth_shift = torch.zeros((ny, nx, 2), dtype=torch.float32, device=device, requires_grad=True)
    elif mode == "cell_offset":
        delta = torch.zeros((num_views, ny, nx, 2), dtype=torch.float32, device=device, requires_grad=True)
    else:
        raise ValueError(f"Unsupported attribution mode: {mode}")
    params = [p for p in (delta, depth_shift) if p is not None]
    return delta, depth_shift, params


def fit_model(
    mode: str,
    samples: list[dict[str, Any]],
    selected_local: np.ndarray,
    selected_viewidxs: np.ndarray,
    selected_uv: np.ndarray,
    fielda: np.ndarray,
    fieldb: np.ndarray,
    fieldc: np.ndarray,
    ny: int,
    nx: int,
    iterations: int,
    lr: float,
    smooth_weight: float,
    mag_weight: float,
    device: torch.device,
) -> dict[str, Any]:
    delta, depth_shift, params = init_model_params(mode, len(selected_viewidxs), ny, nx, device)
    with torch.no_grad():
        base_train, train_obs = evaluate_loss(samples, delta, depth_shift, selected_local, selected_viewidxs, selected_uv, fielda, fieldb, fieldc, "train", device)
        base_val, val_obs = evaluate_loss(samples, delta, depth_shift, selected_local, selected_viewidxs, selected_uv, fielda, fieldb, fieldc, "val", device)
    history = [{"iter": 0, "train": float(base_train.detach().cpu()), "val": float(base_val.detach().cpu())}]
    if not params:
        return {
            "mode": mode,
            "delta": delta,
            "depth_shift": depth_shift,
            "history": history,
            "best_iter": 0,
            "train_obs": int(train_obs),
            "held_out_obs": int(val_obs),
            "initial_train": history[0]["train"],
            "initial_held_out": history[0]["val"],
            "final_train": history[0]["train"],
            "final_held_out": history[0]["val"],
        }

    opt = torch.optim.Adam(params, lr=lr)
    best_val = history[0]["val"]
    best_iter = 0
    best_delta = delta.detach().clone() if delta is not None else None
    best_depth_shift = depth_shift.detach().clone() if depth_shift is not None else None
    for it in range(1, iterations + 1):
        opt.zero_grad()
        train_loss, _ = evaluate_loss(samples, delta, depth_shift, selected_local, selected_viewidxs, selected_uv, fielda, fieldb, fieldc, "train", device)
        loss = train_loss + model_regularizer(delta, depth_shift, smooth_weight, mag_weight)
        loss.backward()
        opt.step()
        with torch.no_grad():
            if delta is not None:
                delta.clamp_(-2.0, 2.0)
            if depth_shift is not None:
                depth_shift.clamp_(-2.0, 2.0)
        if it == iterations or it % max(1, iterations // 10) == 0:
            with torch.no_grad():
                val_loss, _ = evaluate_loss(samples, delta, depth_shift, selected_local, selected_viewidxs, selected_uv, fielda, fieldb, fieldc, "val", device)
            val_float = float(val_loss.detach().cpu())
            if val_float < best_val:
                best_val = val_float
                best_iter = it
                best_delta = delta.detach().clone() if delta is not None else None
                best_depth_shift = depth_shift.detach().clone() if depth_shift is not None else None
            history.append({"iter": it, "train": float(train_loss.detach().cpu()), "val": val_float})
            print(f"{mode} iter={it:04d} train={history[-1]['train']:.6f} val={history[-1]['val']:.6f}")

    with torch.no_grad():
        if delta is not None and best_delta is not None:
            delta.copy_(best_delta)
        if depth_shift is not None and best_depth_shift is not None:
            depth_shift.copy_(best_depth_shift)
        final_train, _ = evaluate_loss(samples, delta, depth_shift, selected_local, selected_viewidxs, selected_uv, fielda, fieldb, fieldc, "train", device)
        final_val, _ = evaluate_loss(samples, delta, depth_shift, selected_local, selected_viewidxs, selected_uv, fielda, fieldb, fieldc, "val", device)

    return {
        "mode": mode,
        "delta": delta,
        "depth_shift": depth_shift,
        "history": history,
        "best_iter": int(best_iter),
        "train_obs": int(train_obs),
        "held_out_obs": int(val_obs),
        "initial_train": history[0]["train"],
        "initial_held_out": history[0]["val"],
        "final_train": float(final_train.detach().cpu()),
        "final_held_out": float(final_val.detach().cpu()),
    }


def plot_loss_curves(histories: dict[str, list[dict[str, float]]], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=150)
    for mode, history in histories.items():
        ax.plot([h["iter"] for h in history], [h["val"] for h in history], label=f"{mode} held-out")
    ax.set_xlabel("iteration")
    ax.set_ylabel("robust affine photometric loss")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_residuals(delta_np: np.ndarray, selected_uv: np.ndarray, output_path: Path) -> None:
    mean_by_view = delta_np.mean(axis=(1, 2))
    mean_by_cell = delta_np.mean(axis=0)
    ny, nx = mean_by_cell.shape[:2]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=150)
    axes[0].quiver(selected_uv[:, 1], selected_uv[:, 0], mean_by_view[:, 0], mean_by_view[:, 1], angles="xy", scale_units="xy", scale=1)
    axes[0].scatter(selected_uv[:, 1], selected_uv[:, 0], s=18, c=np.linalg.norm(mean_by_view, axis=1), cmap="viridis")
    axes[0].set_title("Mean residual by view")
    axes[0].set_xlabel("u offset")
    axes[0].set_ylabel("v offset")
    axes[0].axis("equal")
    axes[0].grid(True, alpha=0.25)
    yy, xx = np.mgrid[0:ny, 0:nx]
    mag = np.linalg.norm(mean_by_cell, axis=2)
    axes[1].quiver(xx, yy, mean_by_cell[:, :, 0], mean_by_cell[:, :, 1], angles="xy", scale_units="xy", scale=1)
    im = axes[1].imshow(mag, origin="upper", alpha=0.35, cmap="magma")
    axes[1].set_title("Mean residual by cell")
    axes[1].set_xlabel("cell x")
    axes[1].set_ylabel("cell y")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="px")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_before_after(
    sample: dict[str, Any],
    delta_np: np.ndarray,
    selected_viewidxs: np.ndarray,
    selected_uv: np.ndarray,
    fielda: np.ndarray,
    fieldb: np.ndarray,
    fieldc: np.ndarray,
    output_path: Path,
) -> None:
    stack = sample["stack"]
    depth = sample["depth"]
    center = stack[40]
    height, width = center.shape
    view_pos = int(np.argmax(np.linalg.norm(delta_np.mean(axis=(1, 2)), axis=1)))
    viewidx = int(selected_viewidxs[view_pos])
    uv_v, uv_u = selected_uv[view_pos]
    x0 = int(np.median(sample["x"]))
    y0 = int(np.median(sample["y"]))
    radius = 48
    x0 = int(np.clip(x0, radius + 2, width - radius - 3))
    y0 = int(np.clip(y0, radius + 2, height - radius - 3))
    yy, xx = np.mgrid[y0 - radius : y0 + radius, x0 - radius : x0 + radius].astype(np.float32)
    cx = np.clip((xx / (width / fielda.shape[0])).astype(int), 0, fielda.shape[0] - 1)
    cy = np.clip((yy / (height / fielda.shape[1])).astype(int), 0, fielda.shape[1] - 1)
    z = depth[yy.astype(int), xx.astype(int)]
    pred = fielda[cx, cy] / (z + fieldb[cx, cy]) + fieldc[cx, cy]
    before_x = xx + pred * uv_u
    before_y = yy + pred * uv_v
    after_x = before_x + delta_np[view_pos, cy, cx, 0]
    after_y = before_y + delta_np[view_pos, cy, cx, 1]

    def sample_patch(wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
        device = torch.device("cpu")
        grid = torch.from_numpy(np.stack([2 * wx / (width - 1) - 1, 2 * wy / (height - 1) - 1], axis=-1)).float()
        img = torch.from_numpy(stack[viewidx]).float().view(1, 1, height, width)
        return F.grid_sample(img, grid.view(1, *grid.shape), mode="bilinear", padding_mode="border", align_corners=True)[0, 0].numpy()

    ref = center[y0 - radius : y0 + radius, x0 - radius : x0 + radius]
    before = sample_patch(before_x, before_y)
    after = sample_patch(after_x, after_y)
    panels = [
        ("center", ref),
        ("before warp", before),
        ("after warp", after),
        ("|before-center|", np.abs(before - ref)),
        ("|after-center|", np.abs(after - ref)),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(12, 2.7), dpi=150)
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=max(1.0, float(img.max())))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{sample['set']} {sample['name']} view={viewidx} uv=({uv_v:.0f},{uv_u:.0f})", fontsize=10)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def fit_reciprocal_zero_b(depths: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(depths) & np.isfinite(values) & (depths > 0)
    if np.sum(valid) < 2:
        return np.asarray([np.nan, np.nan], dtype=np.float64), np.full(values.shape, np.nan, dtype=np.float64)
    design = np.column_stack([1.0 / depths[valid].astype(np.float64), np.ones(int(np.sum(valid)), dtype=np.float64)])
    coef, *_ = np.linalg.lstsq(design, values[valid].astype(np.float64), rcond=None)
    pred = np.full(values.shape, np.nan, dtype=np.float64)
    pred[valid] = coef[0] / depths[valid].astype(np.float64) + coef[1]
    return coef, values.astype(np.float64) - pred


def residual_stats(values: np.ndarray) -> dict[str, float]:
    vals = values[np.isfinite(values)]
    if vals.size == 0:
        return {"n": 0, "rms": float("nan"), "p95_abs": float("nan"), "max_abs": float("nan")}
    return {
        "n": int(vals.size),
        "rms": float(np.sqrt(np.mean(vals * vals))),
        "p95_abs": float(np.percentile(np.abs(vals), 95)),
        "max_abs": float(np.max(np.abs(vals))),
    }


def grouped_rms(values: np.ndarray, group_ids: np.ndarray) -> dict[str, float]:
    rms_values: list[float] = []
    for group_id in np.unique(group_ids[np.isfinite(values)]):
        vals = values[group_ids == group_id]
        vals = vals[np.isfinite(vals)]
        if vals.size:
            rms_values.append(float(np.sqrt(np.mean(vals * vals))))
    if not rms_values:
        return {"p50": float("nan"), "p95": float("nan"), "max": float("nan")}
    arr = np.asarray(rms_values, dtype=np.float64)
    return {"p50": float(np.percentile(arr, 50)), "p95": float(np.percentile(arr, 95)), "max": float(np.max(arr))}


def build_disparity_depth_diagnostic(
    samples: list[dict[str, Any]],
    delta_np: np.ndarray,
    selected_uv: np.ndarray,
    fielda: np.ndarray,
    fieldb: np.ndarray,
    fieldc: np.ndarray,
) -> dict[str, Any]:
    depths: list[np.ndarray] = []
    before: list[np.ndarray] = []
    after: list[np.ndarray] = []
    view_ids: list[np.ndarray] = []
    cell_ids: list[np.ndarray] = []
    set_names: list[np.ndarray] = []
    delta_norms: list[float] = []
    set_to_id = {name: idx for idx, name in enumerate(sorted({sample["set"] for sample in samples}))}
    ny, nx = delta_np.shape[1:3]
    for sample in samples:
        z = sample["z"].astype(np.float64)
        cx = sample["cell_x"].astype(np.int64)
        cy = sample["cell_y"].astype(np.int64)
        base = fielda[cx, cy].astype(np.float64) / (z + fieldb[cx, cy].astype(np.float64)) + fieldc[cx, cy].astype(np.float64)
        cell_id = cy * nx + cx
        for view_pos, uv in enumerate(selected_uv.astype(np.float64)):
            uv_len2 = float(np.dot(uv, uv))
            if uv_len2 <= 0:
                continue
            dn_cell = (delta_np[view_pos, :, :, 0] * uv[1] + delta_np[view_pos, :, :, 1] * uv[0]) / uv_len2
            dn = dn_cell[cy, cx].astype(np.float64)
            depths.append(z)
            before.append(base)
            after.append(base + dn)
            view_ids.append(np.full(z.shape, view_pos, dtype=np.int64))
            cell_ids.append(cell_id.astype(np.int64))
            set_names.append(np.full(z.shape, set_to_id[sample["set"]], dtype=np.int64))
            delta_norms.extend(dn_cell.reshape(-1).astype(float).tolist())
    depth_arr = np.concatenate(depths)
    before_arr = np.concatenate(before)
    after_arr = np.concatenate(after)
    view_arr = np.concatenate(view_ids)
    cell_arr = np.concatenate(cell_ids)
    set_arr = np.concatenate(set_names)
    before_coef, before_res = fit_reciprocal_zero_b(depth_arr, before_arr)
    after_coef, after_res = fit_reciprocal_zero_b(depth_arr, after_arr)
    depth_bins: list[dict[str, Any]] = []
    finite_depth = depth_arr[np.isfinite(depth_arr) & (depth_arr > 0)]
    if finite_depth.size:
        edges = np.quantile(finite_depth, np.linspace(0, 1, 6))
        edges = np.unique(edges)
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (depth_arr >= lo) & (depth_arr <= hi)
            depth_bins.append(
                {
                    "lo": float(lo),
                    "hi": float(hi),
                    "before_rms": residual_stats(before_res[sel])["rms"],
                    "after_rms": residual_stats(after_res[sel])["rms"],
                    "n": int(np.sum(sel)),
                }
            )
    by_set: dict[str, Any] = {}
    for name, sid in set_to_id.items():
        sel = set_arr == sid
        by_set[name] = {
            "before": residual_stats(before_res[sel]),
            "after": residual_stats(after_res[sel]),
        }
    delta_norm_arr = np.asarray(delta_norms, dtype=np.float64)
    return {
        "depth": depth_arr,
        "before": before_arr,
        "after": after_arr,
        "before_residual": before_res,
        "after_residual": after_res,
        "view_ids": view_arr,
        "cell_ids": cell_arr,
        "set_ids": set_arr,
        "set_to_id": set_to_id,
        "summary": {
            "global_fit_b_fixed_zero": {
                "before_a": float(before_coef[0]),
                "before_c": float(before_coef[1]),
                "after_a": float(after_coef[0]),
                "after_c": float(after_coef[1]),
            },
            "before": residual_stats(before_res),
            "after": residual_stats(after_res),
            "by_view_rms": {
                "before": grouped_rms(before_res, view_arr),
                "after": grouped_rms(after_res, view_arr),
            },
            "by_cell_rms": {
                "before": grouped_rms(before_res, cell_arr),
                "after": grouped_rms(after_res, cell_arr),
            },
            "by_depth_bin": depth_bins,
            "by_set": by_set,
            "delta_norm_px": {
                "mean_abs": float(np.mean(np.abs(delta_norm_arr))),
                "rms": float(np.sqrt(np.mean(delta_norm_arr * delta_norm_arr))),
                "p95_abs": float(np.percentile(np.abs(delta_norm_arr), 95)),
                "max_abs": float(np.max(np.abs(delta_norm_arr))),
            },
        },
    }


def plot_disparity_depth_consistency(diag: dict[str, Any], selected_uv: np.ndarray, output_path: Path) -> None:
    rng = np.random.default_rng(0)
    depth = diag["depth"]
    before_res = diag["before_residual"]
    after_res = diag["after_residual"]
    view_ids = diag["view_ids"]
    cell_ids = diag["cell_ids"]
    n = len(depth)
    pick = np.arange(n)
    if n > 18000:
        pick = rng.choice(n, size=18000, replace=False)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=150)
    axes[0, 0].scatter(depth[pick], before_res[pick], s=2, alpha=0.12, linewidths=0)
    axes[0, 0].set_title("Before: residual to global a/z+c")
    axes[0, 1].scatter(depth[pick], after_res[pick], s=2, alpha=0.12, linewidths=0)
    axes[0, 1].set_title("After cell_offset: residual to global a/z+c")
    for ax in axes[0]:
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_xlabel("structured-light projected depth")
        ax.set_ylabel("normalized disparity residual")
        ax.grid(True, alpha=0.2)

    view_rms = []
    for vid in range(len(selected_uv)):
        vals = after_res[view_ids == vid]
        vals = vals[np.isfinite(vals)]
        view_rms.append(float(np.sqrt(np.mean(vals * vals))) if vals.size else np.nan)
    sc = axes[1, 0].scatter(selected_uv[:, 1], selected_uv[:, 0], c=view_rms, s=80, cmap="viridis")
    axes[1, 0].set_title("After residual RMS by view")
    axes[1, 0].set_xlabel("u offset")
    axes[1, 0].set_ylabel("v offset")
    axes[1, 0].axis("equal")
    axes[1, 0].grid(True, alpha=0.25)
    fig.colorbar(sc, ax=axes[1, 0], fraction=0.046, pad=0.04)

    unique_cells = np.unique(cell_ids)
    nx = int(np.max(unique_cells) + 1)
    cell_rms = np.full((nx,), np.nan, dtype=np.float64)
    for cid in unique_cells:
        vals = after_res[cell_ids == cid]
        vals = vals[np.isfinite(vals)]
        if vals.size:
            cell_rms[int(cid)] = np.sqrt(np.mean(vals * vals))
    # Cell ids are cy * nx + cx, infer rectangular grid from 12-cell 20251222 field.
    grid_w = 4 if len(cell_rms) == 12 else int(round(np.sqrt(len(cell_rms))))
    grid_h = int(np.ceil(len(cell_rms) / grid_w))
    heat = np.full((grid_h * grid_w,), np.nan, dtype=np.float64)
    heat[: len(cell_rms)] = cell_rms
    im = axes[1, 1].imshow(heat.reshape(grid_h, grid_w), cmap="magma", origin="upper")
    axes[1, 1].set_title("After residual RMS by cell")
    axes[1, 1].set_xlabel("cell x")
    axes[1, 1].set_ylabel("cell y")
    fig.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_temp_photometric_asset(
    source_mat: Path,
    output_path: Path,
    selected_local: np.ndarray,
    delta_np: np.ndarray,
) -> dict[str, Any]:
    mat = loadmat(str(source_mat))
    fieldoffset = np.asarray(mat["fieldoffset"], dtype=np.float64).copy()
    residual = delta_np.transpose(2, 1, 0, 3).astype(np.float64)
    fieldoffset[:, :, selected_local, :] = fieldoffset[:, :, selected_local, :] - residual
    mat["fieldoffset"] = fieldoffset
    mat["photometric_probe_note"] = np.asarray(
        ["temporary debug asset: fieldoffset_new = fieldoffset_corner - photometric_residual_delta"],
        dtype=object,
    )
    savemat(str(output_path), {k: v for k, v in mat.items() if not k.startswith("__")})
    norm = np.linalg.norm(residual, axis=-1)
    return {
        "path": str(output_path),
        "selected_views": int(len(selected_local)),
        "fieldoffset_update_sign": "fieldoffset_new = fieldoffset_corner - delta",
        "delta_norm_px": {
            "mean": float(np.mean(norm)),
            "p95": float(np.percentile(norm, 95)),
            "max": float(np.max(norm)),
        },
    }


def measured_pointboard_disparity_compare(
    samples: list[dict[str, Any]],
    delta_np: np.ndarray,
    selected_viewidxs: np.ndarray,
    selected_uv: np.ndarray,
    nx: int,
    ny: int,
    max_samples: int = 5,
    match_radius: float = 14.0,
    min_views: int = 6,
) -> dict[str, Any]:
    point_samples = [sample for sample in samples if sample["set"] == "pointboard"][:max_samples]
    before_values: list[np.ndarray] = []
    after_values: list[np.ndarray] = []
    depth_values: list[np.ndarray] = []
    view_ids_all: list[np.ndarray] = []
    outlier_records: list[dict[str, Any]] = []
    sample_summaries: list[dict[str, Any]] = []
    field_viewidxs = [40] + [int(v) for v in selected_viewidxs]
    uv_offsets = np.vstack([np.zeros((1, 2), dtype=np.float32), selected_uv.astype(np.float32)])
    center_local_idx = 0
    for sample in point_samples:
        stack = sample["stack"]
        depth = sample["depth"]
        height, width = sample["height"], sample["width"]
        center_points, *_ = detect_view_points(stack[40])
        if len(center_points) == 0:
            continue
        tracks = np.full((len(center_points), len(field_viewidxs), 2), np.nan, dtype=np.float32)
        tracks[:, center_local_idx, :] = center_points.astype(np.float32)
        for local_idx, viewidx in enumerate(field_viewidxs[1:], start=1):
            points, *_ = detect_view_points(stack[viewidx])
            tracks[:, local_idx, :] = match_points(center_points, points, radius=match_radius)
        depths = sample_depth(depth, center_points)
        matched_counts = np.sum(np.all(np.isfinite(tracks), axis=2), axis=1)
        valid_points = np.isfinite(depths) & (depths > 0) & (matched_counts >= min_views)
        if int(np.sum(valid_points)) < 8:
            continue
        tracks = tracks[valid_points]
        depths = depths[valid_points]
        center_points_valid = center_points[valid_points]
        tracks_after = tracks.copy()
        cell_x = np.clip((center_points_valid[:, 0] / (width / nx)).astype(int), 0, nx - 1)
        cell_y = np.clip((center_points_valid[:, 1] / (height / ny)).astype(int), 0, ny - 1)
        for view_pos in range(len(selected_viewidxs)):
            tracks_after[:, view_pos + 1, :] = tracks_after[:, view_pos + 1, :] - delta_np[view_pos, cell_y, cell_x, :]
        before_norm, before_point_ids, before_view_ids = compute_norm_disparity(tracks, center_local_idx, uv_offsets)
        after_norm, after_point_ids, after_view_ids = compute_norm_disparity(tracks_after, center_local_idx, uv_offsets)
        before_ok = np.isfinite(before_norm) & np.isfinite(depths[before_point_ids])
        after_ok = np.isfinite(after_norm) & np.isfinite(depths[after_point_ids])
        before_values.append(before_norm[before_ok].astype(np.float64))
        after_values.append(after_norm[after_ok].astype(np.float64))
        depth_values.append(depths[before_point_ids][before_ok].astype(np.float64))
        view_ids_all.append(before_view_ids[before_ok].astype(np.int64))
        # Per-sample provisional fit to surface the largest tracking outliers.
        bcoef, bres = fit_reciprocal_zero_b(depths[before_point_ids][before_ok].astype(np.float64), before_norm[before_ok].astype(np.float64))
        acoef, ares = fit_reciprocal_zero_b(depths[after_point_ids][after_ok].astype(np.float64), after_norm[after_ok].astype(np.float64))
        del bcoef, acoef
        point_ids_ok = before_point_ids[before_ok]
        view_ids_ok = before_view_ids[before_ok]
        depths_ok = depths[point_ids_ok]
        order = np.argsort(np.abs(ares[np.isfinite(ares)]))
        finite_idx = np.where(np.isfinite(ares))[0]
        for local in finite_idx[order[-5:]][::-1]:
            pid = int(point_ids_ok[local])
            vid = int(view_ids_ok[local])
            outlier_records.append(
                {
                    "sample": sample["name"],
                    "point_id": pid,
                    "view_local_idx": vid,
                    "viewidx": int(field_viewidxs[vid]),
                    "uv_v": float(uv_offsets[vid, 0]),
                    "uv_u": float(uv_offsets[vid, 1]),
                    "x": float(center_points_valid[pid, 0]),
                    "y": float(center_points_valid[pid, 1]),
                    "depth": float(depths_ok[local]),
                    "corner_residual": float(bres[local]),
                    "photometric_residual": float(ares[local]),
                }
            )
        sample_summaries.append(
            {
                "name": sample["name"],
                "center_points": int(len(center_points)),
                "usable_points": int(len(depths)),
                "before_pairs": int(np.sum(before_ok)),
                "after_pairs": int(np.sum(after_ok)),
                "depth_min": float(np.nanmin(depths)),
                "depth_max": float(np.nanmax(depths)),
            }
        )
    if not before_values:
        return {"warning": "no usable measured pointboard tracks"}
    before_arr = np.concatenate(before_values)
    after_arr = np.concatenate(after_values)
    depth_arr = np.concatenate(depth_values)
    view_arr = np.concatenate(view_ids_all)
    before_coef, before_res = fit_reciprocal_zero_b(depth_arr, before_arr)
    after_coef, after_res = fit_reciprocal_zero_b(depth_arr, after_arr)
    global_order = np.argsort(np.abs(after_res[np.isfinite(after_res)]))
    global_finite = np.where(np.isfinite(after_res))[0]
    global_worst_abs = np.abs(after_res[global_finite[global_order[-20:]]])
    return {
        "samples": sample_summaries,
        "pair_count": int(len(before_arr)),
        "fit_b_fixed_zero": {
            "corner_a": float(before_coef[0]),
            "corner_c": float(before_coef[1]),
            "photometric_a": float(after_coef[0]),
            "photometric_c": float(after_coef[1]),
        },
        "corner_fieldoffset": residual_stats(before_res),
        "photometric_temp_asset": residual_stats(after_res),
        "outliers": {
            "count_abs_gt_0p5": int(np.sum(np.abs(after_res[np.isfinite(after_res)]) > 0.5)),
            "count_abs_gt_1p0": int(np.sum(np.abs(after_res[np.isfinite(after_res)]) > 1.0)),
            "worst_abs_global_top20": global_worst_abs[::-1].astype(float).tolist(),
            "worst_sample_records": sorted(outlier_records, key=lambda item: abs(item["photometric_residual"]), reverse=True)[:20],
        },
        "by_view_rms": {
            "corner_fieldoffset": grouped_rms(before_res, view_arr),
            "photometric_temp_asset": grouped_rms(after_res, view_arr),
        },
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
    if len(selected_viewidxs) == 0:
        raise RuntimeError("No non-center calibrated views selected.")

    rng = np.random.default_rng(args.seed)
    samples: list[dict[str, Any]] = []
    sample_records: list[dict[str, Any]] = []
    for set_name in args.sets:
        remap_dir = remap_dir_for_set(config, set_name)
        for name, stack_path, depth_path in list_samples(remap_dir, args.max_samples_per_set, args.sample_offset):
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
            samples.append(sample)
            sample_records.append(
                {
                    "set": set_name,
                    "name": name,
                    "points": int(len(sample["x"])),
                    "train_points": int(np.sum(sample["train"])),
                    "val_points": int(np.sum(~sample["train"])),
                    "stack_path": str(stack_path),
                    "depth_path": str(depth_path),
                }
            )
    if not samples:
        raise RuntimeError("No usable samples found.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for sample in samples:
        sample["stack_t"] = torch.as_tensor(sample["stack"][selected_viewidxs], dtype=torch.float32, device=device)
        sample["depth_t"] = torch.as_tensor(sample["depth"], dtype=torch.float32, device=device).view(1, 1, sample["height"], sample["width"])
        sample["x_t"] = torch.as_tensor(sample["x"], dtype=torch.float32, device=device)
        sample["y_t"] = torch.as_tensor(sample["y"], dtype=torch.float32, device=device)
        sample["z_t"] = torch.as_tensor(sample["z"], dtype=torch.float32, device=device)
        sample["ref_t"] = torch.as_tensor(sample["ref"], dtype=torch.float32, device=device)
        sample["cell_x_t"] = torch.as_tensor(sample["cell_x"], dtype=torch.long, device=device)
        sample["cell_y_t"] = torch.as_tensor(sample["cell_y"], dtype=torch.long, device=device)
        sample["train_t"] = torch.as_tensor(sample["train"], dtype=torch.bool, device=device)
        sample["val_t"] = ~sample["train_t"]
        sample["fielda_t"] = torch.as_tensor(fielda[sample["cell_x"], sample["cell_y"]], dtype=torch.float32, device=device)
        sample["fieldb_t"] = torch.as_tensor(fieldb[sample["cell_x"], sample["cell_y"]], dtype=torch.float32, device=device)
        sample["fieldc_t"] = torch.as_tensor(fieldc[sample["cell_x"], sample["cell_y"]], dtype=torch.float32, device=device)
    attribution_iterations = args.iterations if args.attribution_iterations is None else args.attribution_iterations
    model_modes = ["baseline", "view_offset", "depth_projection_shift", "cell_offset"]
    model_results = {
        mode: fit_model(
            mode,
            samples,
            selected_local,
            selected_viewidxs,
            selected_uv,
            fielda,
            fieldb,
            fieldc,
            ny,
            nx,
            attribution_iterations,
            args.lr,
            args.smooth_weight,
            args.mag_weight,
            device,
        )
        for mode in model_modes
    }
    best_result = model_results["cell_offset"]
    delta = best_result["delta"]
    if delta is None:
        raise RuntimeError("cell_offset model did not produce a delta tensor.")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    stale_patch = output_dir / "before_after_patches.png"
    if stale_patch.exists():
        stale_patch.unlink()
    delta_np = delta.detach().cpu().numpy()
    plot_loss_curves({mode: result["history"] for mode, result in model_results.items()}, output_dir / "loss_curves.png")
    plot_residuals(delta_np, selected_uv, output_dir / "residual_quiver.png")
    disparity_diag = build_disparity_depth_diagnostic(samples, delta_np, selected_uv, fielda, fieldb, fieldc)
    plot_disparity_depth_consistency(disparity_diag, selected_uv, output_dir / "disparity_depth_consistency.png")
    temp_asset = save_temp_photometric_asset(
        config["paths"]["field_calib"]["asset_dir"] / "field_calibration.mat",
        output_dir / "field_calibration_photometric_probe.mat",
        selected_local,
        delta_np,
    )
    measured_compare = measured_pointboard_disparity_compare(samples, delta_np, selected_viewidxs, selected_uv, nx, ny)
    holdout_compare: dict[str, Any] | None = None
    if args.holdout_samples > 0:
        holdout_samples: list[dict[str, Any]] = []
        pointboard_dir = remap_dir_for_set(config, "pointboard")
        for name, stack_path, depth_path in list_samples(pointboard_dir, args.holdout_samples, args.holdout_sample_offset):
            holdout_samples.append(load_tracking_sample(stack_path, depth_path, "pointboard", name))
        if holdout_samples:
            holdout_compare = measured_pointboard_disparity_compare(
                holdout_samples,
                delta_np,
                selected_viewidxs,
                selected_uv,
                nx,
                ny,
                max_samples=args.holdout_samples,
            )

    final_train = best_result["final_train"]
    final_val = best_result["final_held_out"]
    zero_delta = torch.zeros_like(delta)
    set_metrics: dict[str, Any] = {}
    for set_name in sorted({sample["set"] for sample in samples}):
        subset = [sample for sample in samples if sample["set"] == set_name]
        with torch.no_grad():
            s0_train, s0_train_obs = evaluate_loss(subset, zero_delta, None, selected_local, selected_viewidxs, selected_uv, fielda, fieldb, fieldc, "train", device)
            s0_val, s0_val_obs = evaluate_loss(subset, zero_delta, None, selected_local, selected_viewidxs, selected_uv, fielda, fieldb, fieldc, "val", device)
            s1_train, _ = evaluate_loss(subset, delta, None, selected_local, selected_viewidxs, selected_uv, fielda, fieldb, fieldc, "train", device)
            s1_val, _ = evaluate_loss(subset, delta, None, selected_local, selected_viewidxs, selected_uv, fielda, fieldb, fieldc, "val", device)
        set_metrics[set_name] = {
            "train_obs": int(s0_train_obs),
            "held_out_obs": int(s0_val_obs),
            "initial_train": float(s0_train.detach().cpu()),
            "initial_held_out": float(s0_val.detach().cpu()),
            "final_train": float(s1_train.detach().cpu()),
            "final_held_out": float(s1_val.detach().cpu()),
            "held_out_improvement_fraction": float((float(s0_val.detach().cpu()) - float(s1_val.detach().cpu())) / max(float(s0_val.detach().cpu()), 1e-9)),
        }
    summary = {
        "config": args.config,
        "device": str(device),
        "model": "attribution comparison: baseline, delta[view,xy], depth_projection_shift[cell,xy], delta[view,cell_y,cell_x,xy]",
        "output_files": [
            "summary.json",
            "loss_curves.png",
            "residual_quiver.png",
            "disparity_depth_consistency.png",
            "field_calibration_photometric_probe.mat",
        ],
        "samples": sample_records,
        "selected_views": [
            {"viewidx": int(v), "uv_v": float(uv[0]), "uv_u": float(uv[1])}
            for v, uv in zip(selected_viewidxs, selected_uv)
        ],
        "cell_grid": {"nx": int(nx), "ny": int(ny)},
        "observations": {"train": int(best_result["train_obs"]), "held_out": int(best_result["held_out_obs"])},
        "loss": {
            "initial_train": best_result["initial_train"],
            "initial_held_out": best_result["initial_held_out"],
            "final_train": final_train,
            "final_held_out": final_val,
            "best_iter": int(best_result["best_iter"]),
            "train_improvement_fraction": float((best_result["initial_train"] - final_train) / max(best_result["initial_train"], 1e-9)),
            "held_out_improvement_fraction": float((best_result["initial_held_out"] - final_val) / max(best_result["initial_held_out"], 1e-9)),
        },
        "attribution": {
            mode: {
                "best_iter": int(result["best_iter"]),
                "initial_train": float(result["initial_train"]),
                "initial_held_out": float(result["initial_held_out"]),
                "final_train": float(result["final_train"]),
                "final_held_out": float(result["final_held_out"]),
                "held_out_improvement_fraction": float(
                    (float(result["initial_held_out"]) - float(result["final_held_out"]))
                    / max(float(result["initial_held_out"]), 1e-9)
                ),
            }
            for mode, result in model_results.items()
        },
        "loss_by_set": set_metrics,
        "delta_px": {
            "mean_abs": float(np.mean(np.abs(delta_np))),
            "rms": float(np.sqrt(np.mean(delta_np * delta_np))),
            "p95_norm_by_view_cell": float(np.percentile(np.linalg.norm(delta_np, axis=-1), 95)),
            "max_norm_by_view_cell": float(np.max(np.linalg.norm(delta_np, axis=-1))),
            "mean_by_view_xy": delta_np.mean(axis=(1, 2)).tolist(),
            "mean_by_cell_xy": delta_np.mean(axis=0).tolist(),
        },
        "temporary_asset": temp_asset,
        "measured_pointboard_disparity_compare": measured_compare,
        "heldout_pointboard_disparity_compare": holdout_compare,
        "disparity_depth_consistency": disparity_diag["summary"],
        "history": {mode: result["history"] for mode, result in model_results.items()},
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {output_dir}")


if __name__ == "__main__":
    main()
