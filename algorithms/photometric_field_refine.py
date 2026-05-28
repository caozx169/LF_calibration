from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import tifffile as tif
import torch
import torch.nn.functional as F


def list_depth_samples(
    remap_dir: Path,
    max_count: int,
    sample_offset: int = 0,
    stack_postfix: str = ".tif",
    allow_interp_fallback: bool = False,
) -> list[tuple[str, Path, Path]]:
    samples: list[tuple[str, Path, Path]] = []
    for z_path in sorted(remap_dir.glob("*_z_proj.tif"))[max(0, sample_offset):]:
        name = z_path.name.replace("_z_proj.tif", "")
        stack_path = remap_dir / f"{name}{stack_postfix}"
        if not stack_path.exists() and allow_interp_fallback:
            stack_path = remap_dir / f"{name}_interp.tif"
        if stack_path.exists():
            samples.append((name, stack_path, z_path))
        if max_count > 0 and len(samples) >= max_count:
            break
    return samples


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
        valid_depth &= np.hypot(zx, zy) < depth_edge_mm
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
        raise ValueError(f"Expected stack shape (V,H,W), got {stack.shape}: {stack_path}")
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
                continue
            yy = yy + max(y0, margin)
            xx = xx + max(x0, margin)
            count = min(points_per_cell, len(xx))
            pick = rng.choice(len(xx), size=count, replace=False)
            yy = yy[pick]
            xx = xx[pick]
            xs.append(xx.astype(np.float32))
            ys.append(yy.astype(np.float32))
            zs.append(depth[yy, xx].astype(np.float32))
            refs.append(center[yy, xx].astype(np.float32))
            cell_xs.append(np.full(count, cx, dtype=np.int64))
            cell_ys.append(np.full(count, cy, dtype=np.int64))
            splits.append((rng.random(count) < 0.7).astype(bool))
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
    }


def prepare_sample_tensors(
    samples: list[dict[str, Any]],
    selected_viewidxs: np.ndarray,
    fielda: np.ndarray,
    fieldb: np.ndarray,
    fieldc: np.ndarray,
    device: torch.device,
) -> None:
    for sample in samples:
        sample["stack_t"] = torch.as_tensor(sample["stack"][selected_viewidxs], dtype=torch.float32, device=device)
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


def evaluate_loss(
    samples: list[dict[str, Any]],
    delta: torch.Tensor,
    selected_viewidxs: np.ndarray,
    selected_uv: np.ndarray,
    split: str,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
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
        cx = sample["cell_x_t"][split_mask]
        cy = sample["cell_y_t"][split_mask]
        a = sample["fielda_t"][split_mask]
        b = sample["fieldb_t"][split_mask]
        c = sample["fieldc_t"][split_mask]
        stack = sample["stack_t"]
        _, height, width = stack.shape
        pred = a / (z + b) + c
        for view_pos, _viewidx in enumerate(selected_viewidxs):
            uv_v = float(selected_uv[view_pos, 0])
            uv_u = float(selected_uv[view_pos, 1])
            dxy = delta[view_pos, cy, cx, :]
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


def fit_cell_offsets(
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
) -> dict[str, Any]:
    delta = torch.zeros((len(selected_viewidxs), ny, nx, 2), dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    with torch.no_grad():
        base_train, train_obs = evaluate_loss(samples, delta, selected_viewidxs, selected_uv, "train", device)
        base_val, val_obs = evaluate_loss(samples, delta, selected_viewidxs, selected_uv, "val", device)
    history = [{"iter": 0, "train": float(base_train.detach().cpu()), "val": float(base_val.detach().cpu())}]
    best_val = history[0]["val"]
    best_iter = 0
    best_delta = delta.detach().clone()
    for it in range(1, iterations + 1):
        opt.zero_grad()
        train_loss, _ = evaluate_loss(samples, delta, selected_viewidxs, selected_uv, "train", device)
        loss = train_loss + delta_regularizer(delta, smooth_weight, mag_weight)
        loss.backward()
        opt.step()
        with torch.no_grad():
            delta.clamp_(-2.0, 2.0)
        if it == iterations or it % max(1, iterations // 10) == 0:
            with torch.no_grad():
                val_loss, _ = evaluate_loss(samples, delta, selected_viewidxs, selected_uv, "val", device)
            val_float = float(val_loss.detach().cpu())
            if val_float < best_val:
                best_val = val_float
                best_iter = it
                best_delta = delta.detach().clone()
            history.append({"iter": it, "train": float(train_loss.detach().cpu()), "val": val_float})
            print(f"cell_offset iter={it:04d} train={history[-1]['train']:.6f} val={history[-1]['val']:.6f}")
    with torch.no_grad():
        delta.copy_(best_delta)
        final_train, _ = evaluate_loss(samples, delta, selected_viewidxs, selected_uv, "train", device)
        final_val, _ = evaluate_loss(samples, delta, selected_viewidxs, selected_uv, "val", device)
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
