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
) -> list[tuple[str, Path, Path]]:
    samples: list[tuple[str, Path, Path]] = []
    for z_path in sorted(remap_dir.glob("*_z_proj.tif"))[max(0, sample_offset):]:
        name = z_path.name.replace("_z_proj.tif", "")
        stack_path = remap_dir / f"{name}.tif"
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
    stack_viewidxs: np.ndarray,
    selected_viewidxs: np.ndarray,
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
    stack_viewidxs = np.asarray(stack_viewidxs, dtype=np.int64).reshape(-1)
    if len(stack_viewidxs) != stack.shape[0]:
        raise ValueError(
            f"stack_viewidxs length {len(stack_viewidxs)} does not match stack pages {stack.shape[0]}: {stack_path}"
        )
    page_by_viewidx = {int(viewidx): page for page, viewidx in enumerate(stack_viewidxs)}
    missing_viewidxs = [
        int(viewidx)
        for viewidx in np.concatenate(([center_viewidx], np.asarray(selected_viewidxs, dtype=np.int64).reshape(-1)))
        if int(viewidx) not in page_by_viewidx
    ]
    if missing_viewidxs:
        raise ValueError(f"Stack is missing required viewidxs {missing_viewidxs}: {stack_path}")
    center = stack[page_by_viewidx[center_viewidx]]
    height, width = center.shape
    mask = safe_gradient_mask(center, depth, grad_percentile, depth_edge_mm)

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    zs: list[np.ndarray] = []
    refs: list[np.ndarray] = []
    cell_xs: list[np.ndarray] = []
    cell_ys: list[np.ndarray] = []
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
    if not xs:
        return None
    return {
        "set": set_name,
        "name": sample_name,
        "stack_path": str(stack_path),
        "depth_path": str(depth_path),
        "stack": stack[[page_by_viewidx[int(viewidx)] for viewidx in selected_viewidxs]].astype(np.float16),
        "stack_viewidxs": stack_viewidxs.astype(np.int64),
        "height": height,
        "width": width,
        "x": np.concatenate(xs),
        "y": np.concatenate(ys),
        "z": np.concatenate(zs),
        "ref": np.concatenate(refs),
        "cell_x": np.concatenate(cell_xs),
        "cell_y": np.concatenate(cell_ys),
    }


def prepare_sample_tensors(
    samples: list[dict[str, Any]],
    selected_viewidxs: np.ndarray,
    model_a: np.ndarray,
    model_b: np.ndarray,
    model_c: np.ndarray,
    device: torch.device,
) -> None:
    for sample in samples:
        sample["x_t"] = torch.as_tensor(sample["x"], dtype=torch.float32, device=device)
        sample["y_t"] = torch.as_tensor(sample["y"], dtype=torch.float32, device=device)
        sample["z_t"] = torch.as_tensor(sample["z"], dtype=torch.float32, device=device)
        sample["ref_t"] = torch.as_tensor(sample["ref"], dtype=torch.float32, device=device)
        sample["cell_x_t"] = torch.as_tensor(sample["cell_x"], dtype=torch.long, device=device)
        sample["cell_y_t"] = torch.as_tensor(sample["cell_y"], dtype=torch.long, device=device)
        sample["a_t"] = torch.as_tensor(model_a[sample["cell_x"], sample["cell_y"]], dtype=torch.float32, device=device)
        sample["b_t"] = torch.as_tensor(model_b[sample["cell_x"], sample["cell_y"]], dtype=torch.float32, device=device)
        sample["c_t"] = torch.as_tensor(model_c[sample["cell_x"], sample["cell_y"]], dtype=torch.float32, device=device)


def prepare_batched_data(
    samples: list[dict[str, Any]],
    model_a: np.ndarray,
    model_b: np.ndarray,
    model_c: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Pre-batch all sample data into padded GPU tensors for vectorized evaluation."""
    N = len(samples)
    max_pts = max(len(s["x"]) for s in samples)
    first_stack = np.asarray(samples[0]["stack"])
    V, H, W = first_stack.shape

    x = torch.zeros(N, max_pts, device=device)
    y = torch.zeros(N, max_pts, device=device)
    z = torch.zeros(N, max_pts, device=device)
    ref = torch.zeros(N, max_pts, device=device)
    cell_x = torch.zeros(N, max_pts, dtype=torch.long, device=device)
    cell_y = torch.zeros(N, max_pts, dtype=torch.long, device=device)
    a_vals = torch.zeros(N, max_pts, device=device)
    b_vals = torch.zeros(N, max_pts, device=device)
    c_vals = torch.zeros(N, max_pts, device=device)
    valid = torch.zeros(N, max_pts, dtype=torch.bool, device=device)
    stacks = torch.zeros(N, V, H, W, dtype=torch.float16, device=device)

    for i, s in enumerate(samples):
        n = len(s["x"])
        x[i, :n] = torch.as_tensor(s["x"], dtype=torch.float32)
        y[i, :n] = torch.as_tensor(s["y"], dtype=torch.float32)
        z[i, :n] = torch.as_tensor(s["z"], dtype=torch.float32)
        ref[i, :n] = torch.as_tensor(s["ref"], dtype=torch.float32)
        cx_np, cy_np = s["cell_x"], s["cell_y"]
        cell_x[i, :n] = torch.as_tensor(cx_np, dtype=torch.long)
        cell_y[i, :n] = torch.as_tensor(cy_np, dtype=torch.long)
        a_vals[i, :n] = torch.as_tensor(model_a[cx_np, cy_np], dtype=torch.float32)
        b_vals[i, :n] = torch.as_tensor(model_b[cx_np, cy_np], dtype=torch.float32)
        c_vals[i, :n] = torch.as_tensor(model_c[cx_np, cy_np], dtype=torch.float32)
        valid[i, :n] = True
        stacks[i] = torch.as_tensor(np.asarray(s["stack"]), dtype=torch.float16)

    return {
        "x": x, "y": y, "z": z, "ref": ref,
        "cell_x": cell_x, "cell_y": cell_y,
        "a": a_vals, "b": b_vals, "c": c_vals,
        "valid": valid, "stacks": stacks,
        "N": N, "V": V, "H": H, "W": W, "max_pts": max_pts,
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


def evaluate_loss_batched(
    batch: dict[str, Any],
    corner_offsets: torch.Tensor,
    delta: torch.Tensor,
    selected_uv: np.ndarray,
    device: torch.device,
    sample_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """Vectorized loss: loops over V views, batches all N samples per view."""
    x, y, z, ref = batch["x"], batch["y"], batch["z"], batch["ref"]
    cx, cy = batch["cell_x"], batch["cell_y"]
    a, b, c = batch["a"], batch["b"], batch["c"]
    base_valid = batch["valid"]
    stacks = batch["stacks"]
    N, V, H, W = batch["N"], batch["V"], batch["H"], batch["W"]

    if sample_mask is not None:
        # Mask out excluded samples by zeroing their valid flags
        valid = base_valid & sample_mask[:, None]
    else:
        valid = base_valid

    pred = a / (z + b) + c  # (N, P)
    total = corner_offsets + delta  # (V, ny, nx, 2)

    uv_t = torch.as_tensor(selected_uv, dtype=torch.float32, device=device)  # (V, 2)

    losses: list[torch.Tensor] = []
    total_obs = 0

    for v in range(V):
        off = total[v, cy, cx, :]  # (N, P, 2)
        wx = x + pred * uv_t[v, 1] - off[:, :, 0]  # (N, P)
        wy = y + pred * uv_t[v, 0] - off[:, :, 1]  # (N, P)

        ok = valid & (wx >= 1.0) & (wx <= W - 2.0) & (wy >= 1.0) & (wy <= H - 2.0)
        ok_count = ok.float().sum(dim=1)  # (N,)
        pair_valid = ok_count >= 64  # (N,)

        if not pair_valid.any():
            continue

        gx = 2.0 * wx / (W - 1) - 1.0
        gy = 2.0 * wy / (H - 1) - 1.0
        grid = torch.stack((gx, gy), dim=-1).unsqueeze(1)  # (N, 1, P, 2)

        view_imgs = stacks[:, v].float().unsqueeze(1)  # (N, 1, H, W)
        sampled = F.grid_sample(
            view_imgs, grid, mode="bilinear", padding_mode="border", align_corners=True,
        ).squeeze(1).squeeze(1)  # (N, P)

        # Vectorized robust affine loss per sample
        ok_f = ok.float()
        ok_c = ok_count.clamp(min=1)
        s_mean = (sampled * ok_f).sum(1) / ok_c  # (N,)
        r_mean = (ref * ok_f).sum(1) / ok_c  # (N,)

        s_c = (sampled - s_mean[:, None]) * ok_f
        r_c = (ref - r_mean[:, None]) * ok_f

        alpha = (s_c * r_c).sum(1) / (r_c.square().sum(1) + 1e-5)  # (N,)
        beta = s_mean - alpha * r_mean

        residual = (sampled - alpha[:, None] * ref - beta[:, None]) * ok_f
        robust = torch.sqrt(residual.square() + 1e-4)
        per_sample = (robust * ok_f).sum(1) / ok_c  # (N,)

        valid_losses = per_sample[pair_valid]
        losses.append(valid_losses)
        total_obs += int((ok_count * pair_valid.float()).sum().item())

    if not losses:
        return torch.tensor(float("nan"), device=device), 0
    return torch.cat(losses).mean(), total_obs


def evaluate_loss(
    samples: list[dict[str, Any]],
    corner_offsets: torch.Tensor,
    delta: torch.Tensor,
    selected_viewidxs: np.ndarray,
    selected_uv: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    """Legacy per-sample loop version, kept for evaluate_by_source / evaluate_image_heldout."""
    losses: list[torch.Tensor] = []
    point_total = 0
    for sample in samples:
        if int(sample["x_t"].numel()) < 64:
            continue
        x = sample["x_t"]
        y = sample["y_t"]
        z = sample["z_t"]
        ref = sample["ref_t"]
        cx = sample["cell_x_t"]
        cy = sample["cell_y_t"]
        a = sample["a_t"]
        b = sample["b_t"]
        c = sample["c_t"]
        stack = torch.as_tensor(sample["stack"], dtype=torch.float32, device=device)
        _, height, width = stack.shape
        pred = a / (z + b) + c
        for view_pos, _viewidx in enumerate(selected_viewidxs):
            uv_v = float(selected_uv[view_pos, 0])
            uv_u = float(selected_uv[view_pos, 1])
            total_offset = corner_offsets[view_pos, cy, cx, :] + delta[view_pos, cy, cx, :]
            wx = x + pred * uv_u - total_offset[:, 0]
            wy = y + pred * uv_v - total_offset[:, 1]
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
    corner_offsets: torch.Tensor,
    selected_viewidxs: np.ndarray,
    selected_uv: np.ndarray,
    ny: int,
    nx: int,
    iterations: int,
    lr: float,
    smooth_weight: float,
    mag_weight: float,
    device: torch.device,
    batch: dict[str, Any] | None = None,
    batch_sample_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    use_batched = batch is not None
    delta = torch.zeros((len(selected_viewidxs), ny, nx, 2), dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)

    def _eval(d: torch.Tensor) -> tuple[torch.Tensor, int]:
        if use_batched:
            return evaluate_loss_batched(batch, corner_offsets, d, selected_uv, device, batch_sample_mask)
        return evaluate_loss(samples, corner_offsets, d, selected_viewidxs, selected_uv, device)

    with torch.no_grad():
        base_loss, base_obs = _eval(delta)
    history = [{"iter": 0, "loss": float(base_loss.detach().cpu())}]
    best_loss = history[0]["loss"]
    best_iter = 0
    best_delta = delta.detach().clone()
    for it in range(1, iterations + 1):
        opt.zero_grad()
        data_loss, _ = _eval(delta)
        loss = data_loss + delta_regularizer(delta, smooth_weight, mag_weight)
        loss.backward()
        opt.step()
        with torch.no_grad():
            delta.clamp_(-2.0, 2.0)
        if it == iterations or it % max(1, iterations // 10) == 0:
            with torch.no_grad():
                current_loss, _ = _eval(delta)
            loss_float = float(current_loss.detach().cpu())
            if loss_float < best_loss:
                best_loss = loss_float
                best_iter = it
                best_delta = delta.detach().clone()
            history.append({"iter": it, "loss": loss_float})
            print(f"cell_offset iter={it:04d} loss={loss_float:.6f}", flush=True)
    with torch.no_grad():
        delta.copy_(best_delta)
        final_loss, _ = _eval(delta)
    return {
        "delta": delta,
        "history": history,
        "best_iter": int(best_iter),
        "obs": int(base_obs),
        "initial_loss": history[0]["loss"],
        "final_loss": float(final_loss.detach().cpu()),
    }
