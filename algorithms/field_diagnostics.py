from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat


def _setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    return plt, Rectangle


def _as_strings(value: Any) -> list[str]:
    arr = np.asarray(value, dtype=object).reshape(-1)
    out: list[str] = []
    for item in arr:
        if isinstance(item, np.ndarray):
            if item.dtype.kind in {"U", "S"}:
                out.append("".join(item.reshape(-1).astype(str).tolist()).strip())
            elif item.size == 1:
                out.append(str(item.reshape(-1)[0]).strip())
            else:
                out.append(str(item).strip())
        else:
            out.append(str(item).strip())
    return out


def _block_point_indices(block_points: np.ndarray, num_points: int) -> tuple[np.ndarray, np.ndarray]:
    ny, nx = block_points.shape
    block_x = np.full(num_points, -1, dtype=np.int64)
    block_y = np.full(num_points, -1, dtype=np.int64)
    for y in range(ny):
        for x in range(nx):
            raw = np.asarray(block_points[y, x]).reshape(-1)
            if raw.size == 0:
                continue
            indices = raw.astype(np.int64) - 1
            indices = indices[(indices >= 0) & (indices < num_points)]
            block_x[indices] = x
            block_y[indices] = y
    return block_x, block_y


def _draw_block_grid(ax: Any, image_size: np.ndarray, block_size: np.ndarray) -> None:
    _plt, Rectangle = _setup_matplotlib()
    height, width = int(image_size[0]), int(image_size[1])
    bh, bw = int(block_size[0]), int(block_size[1])
    for y0 in range(0, height, bh):
        for x0 in range(0, width, bw):
            ax.add_patch(
                Rectangle(
                    (x0, y0),
                    min(bw, width - x0),
                    min(bh, height - y0),
                    fill=False,
                    edgecolor="#d62728",
                    linewidth=0.8,
                    alpha=0.7,
                )
            )


def _compute_residual_payload(mat: dict[str, Any]) -> dict[str, Any]:
    impts = np.asarray(mat["impts2d_valid"], dtype=np.float64)
    depths = np.asarray(mat["depths_valid"], dtype=np.float64).reshape(-1)
    disparitys = np.asarray(mat["disparitys"], dtype=np.float64)
    uv_offsets = np.asarray(mat["uv_offsets"], dtype=np.float64)
    fielda = np.asarray(mat["fielda"], dtype=np.float64)
    fieldb = np.asarray(mat["fieldb"], dtype=np.float64)
    fieldc = np.asarray(mat["fieldc"], dtype=np.float64)
    fieldoffset = np.asarray(mat["fieldoffset"], dtype=np.float64)
    block_x, block_y = _block_point_indices(np.asarray(mat["blockPoints"], dtype=object), len(depths))
    valid_points = (block_x >= 0) & (block_y >= 0) & np.isfinite(depths)
    center_local = int(np.where(np.all(uv_offsets == 0, axis=1))[0][0])
    non_center = np.where(np.any(uv_offsets != 0, axis=1))[0]

    records: list[tuple[int, int, int, float, float, float, float, float, float, float]] = []
    nx, ny = fielda.shape
    sum_sq = np.zeros((nx, ny), dtype=np.float64)
    raw_sum_sq = np.zeros((nx, ny), dtype=np.float64)
    sum_abs_count = np.zeros((nx, ny), dtype=np.int64)
    residual_values: list[list[list[float]]] = [[[] for _ in range(ny)] for _ in range(nx)]
    raw_residual_values: list[list[list[float]]] = [[[] for _ in range(ny)] for _ in range(nx)]
    residual_pairs: list[list[list[tuple[float, float, float]]]] = [[[] for _ in range(ny)] for _ in range(nx)]
    vec_sum = np.zeros((nx, ny, 2), dtype=np.float64)
    global_raw_residuals: list[float] = []
    global_residuals: list[float] = []
    global_depths: list[float] = []
    global_preds: list[float] = []

    for point_idx in np.where(valid_points)[0]:
        bx = int(block_x[point_idx])
        by = int(block_y[point_idx])
        depth = float(depths[point_idx])
        pred = float(fielda[bx, by] / (depth + fieldb[bx, by]) + fieldc[bx, by])
        for local_view in non_center:
            uv_v, uv_u = uv_offsets[local_view]
            uv_len = float(np.hypot(uv_v, uv_u))
            if uv_len <= 0:
                continue
            raw = disparitys[local_view, point_idx, :]
            corrected = disparitys[local_view, point_idx, :] + fieldoffset[bx, by, local_view, :]
            if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(corrected)):
                continue
            raw_norm_disp = (raw[0] * (uv_u / uv_len) + raw[1] * (uv_v / uv_len)) / uv_len
            raw_residual = float(raw_norm_disp - pred)
            norm_disp = (corrected[0] * (uv_u / uv_len) + corrected[1] * (uv_v / uv_len)) / uv_len
            residual = float(norm_disp - pred)
            ideal = np.asarray([pred * uv_u, pred * uv_v], dtype=np.float64)
            vec_residual = corrected - ideal
            sum_sq[bx, by] += residual * residual
            raw_sum_sq[bx, by] += raw_residual * raw_residual
            sum_abs_count[bx, by] += 1
            residual_values[bx][by].append(abs(residual))
            raw_residual_values[bx][by].append(abs(raw_residual))
            residual_pairs[bx][by].append((depth, raw_residual, residual))
            vec_sum[bx, by, :] += vec_residual
            global_depths.append(depth)
            global_preds.append(pred)
            global_raw_residuals.append(raw_residual)
            global_residuals.append(residual)
            records.append(
                (
                    point_idx,
                    bx,
                    by,
                    int(np.asarray(mat["viewidxs"]).reshape(-1)[local_view]) - 1,
                    depth,
                    float(impts[point_idx, 0, center_local]),
                    float(impts[point_idx, 1, center_local]),
                    float(uv_v),
                    float(uv_u),
                    residual,
                )
            )

    rms = np.full((nx, ny), np.nan, dtype=np.float64)
    raw_rms = np.full((nx, ny), np.nan, dtype=np.float64)
    p95 = np.full((nx, ny), np.nan, dtype=np.float64)
    raw_p95 = np.full((nx, ny), np.nan, dtype=np.float64)
    mean_vec = np.full((nx, ny, 2), np.nan, dtype=np.float64)
    for bx in range(nx):
        for by in range(ny):
            count = sum_abs_count[bx, by]
            if count <= 0:
                continue
            rms[bx, by] = np.sqrt(sum_sq[bx, by] / count)
            raw_rms[bx, by] = np.sqrt(raw_sum_sq[bx, by] / count)
            p95[bx, by] = np.percentile(residual_values[bx][by], 95)
            raw_p95[bx, by] = np.percentile(raw_residual_values[bx][by], 95)
            mean_vec[bx, by, :] = vec_sum[bx, by, :] / count

    return {
        "impts": impts,
        "depths": depths,
        "block_x": block_x,
        "block_y": block_y,
        "center_local": center_local,
        "non_center": non_center,
        "records": records,
        "rms": rms,
        "raw_rms": raw_rms,
        "p95": p95,
        "raw_p95": raw_p95,
        "mean_vec": mean_vec,
        "residual_pairs": residual_pairs,
        "global_depths": np.asarray(global_depths, dtype=np.float64),
        "global_preds": np.asarray(global_preds, dtype=np.float64),
        "global_raw_residuals": np.asarray(global_raw_residuals, dtype=np.float64),
        "global_residuals": np.asarray(global_residuals, dtype=np.float64),
    }


def _save_corner_coverage(mat: dict[str, Any], payload: dict[str, Any], out: Path) -> None:
    plt, _Rectangle = _setup_matplotlib()
    image_size = np.asarray(mat["image_size"]).reshape(-1)
    block_size = np.asarray(mat["block_size"]).reshape(-1)
    impts = payload["impts"]
    center = payload["center_local"]
    valid_files = np.asarray(mat["valid_files"]).reshape(-1).astype(bool)
    reasons = _as_strings(mat["invalid_reasons"])
    reason_names = sorted(set(reasons))
    counts = [sum(reason == name for reason in reasons) for name in reason_names]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    ax = axes[0]
    ax.scatter(impts[:, 0, center], impts[:, 1, center], s=4, alpha=0.45)
    _draw_block_grid(ax, image_size, block_size)
    ax.set_title("Center-view detected corner coverage")
    ax.set_xlim(0, int(image_size[1]))
    ax.set_ylim(int(image_size[0]), 0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    ax = axes[1]
    colors = ["#2ca02c" if name == "valid" else "#d62728" for name in reason_names]
    ax.barh(reason_names, counts, color=colors)
    ax.set_title(f"Stack validity: {int(valid_files.sum())}/{len(valid_files)} valid")
    ax.set_xlabel("count")
    fig.savefig(out / "01_corner_detection_coverage.png", dpi=180)
    plt.close(fig)


def _save_depth_disparity_fit(mat: dict[str, Any], payload: dict[str, Any], out: Path) -> None:
    plt, _Rectangle = _setup_matplotlib()
    fielda = np.asarray(mat["fielda"], dtype=np.float64)
    fieldb = np.asarray(mat["fieldb"], dtype=np.float64)
    fieldc = np.asarray(mat["fieldc"], dtype=np.float64)
    rms = payload["rms"]
    raw_rms = payload["raw_rms"]
    residual_pairs = payload["residual_pairs"]
    rng = np.random.default_rng(17)
    blocks = _select_representative_blocks(rms)
    fig, axes = plt.subplots(len(blocks), 3, figsize=(15, 4.2 * len(blocks)), constrained_layout=True, squeeze=False)
    for row, (label, bx, by) in enumerate(blocks):
        pairs = np.asarray(residual_pairs[bx][by], dtype=np.float64)
        if pairs.size == 0:
            for ax in axes[row]:
                ax.set_axis_off()
            continue
        if pairs.shape[0] > 6000:
            pairs = pairs[rng.choice(pairs.shape[0], size=6000, replace=False)]
        depth = pairs[:, 0]
        raw_residual = pairs[:, 1]
        corrected_residual = pairs[:, 2]
        pred = fielda[bx, by] / (depth + fieldb[bx, by]) + fieldc[bx, by]
        x_line = np.linspace(np.nanpercentile(depth, 1), np.nanpercentile(depth, 99), 200)
        y_line = fielda[bx, by] / (x_line + fieldb[bx, by]) + fieldc[bx, by]

        ax = axes[row, 0]
        ax.scatter(depth, pred + raw_residual, s=2, alpha=0.12, color="#7f7f7f", label="raw")
        ax.scatter(depth, pred + corrected_residual, s=2, alpha=0.22, color="#1f77b4", label="corner offset")
        ax.plot(x_line, y_line, color="#d62728", linewidth=1.3, label="a/(z+b)+c")
        ax.set_title(f"{label} block ({bx},{by}) norm disparity")
        ax.set_xlabel("depth")
        ax.set_ylabel("norm disparity")
        ax.legend(markerscale=4, fontsize=8)

        ax = axes[row, 1]
        if depth.size > 2500:
            keep = rng.choice(depth.size, size=2500, replace=False)
        else:
            keep = np.arange(depth.size)
        ax.scatter(depth[keep], raw_residual[keep], s=2, alpha=0.18, color="#7f7f7f", label="raw")
        ax.scatter(depth[keep], corrected_residual[keep], s=2, alpha=0.25, color="#1f77b4", label="corner offset")
        ax.axhline(0, color="#d62728", linewidth=1)
        ax.set_title(f"Residual vs depth, RMS {raw_rms[bx, by]:.3f}->{rms[bx, by]:.3f}")
        ax.set_xlabel("depth")
        ax.set_ylabel("residual")
        ax.legend(markerscale=4, fontsize=8)

        ax = axes[row, 2]
        lo, hi = np.nanpercentile(np.concatenate([raw_residual, corrected_residual]), [1, 99])
        bins = np.linspace(lo, hi, 60)
        ax.hist(raw_residual, bins=bins, color="#7f7f7f", alpha=0.45, density=True, label="raw")
        ax.hist(corrected_residual, bins=bins, color="#1f77b4", alpha=0.55, density=True, label="corner offset")
        ax.axvline(0, color="#d62728", linewidth=1)
        ax.set_title("Residual distribution")
        ax.set_xlabel("residual")
        ax.set_ylabel("density")
        ax.legend(fontsize=8)
    fig.suptitle("Representative blocks: raw vs corner-fieldoffset corrected", y=0.995)
    fig.savefig(out / "02_depth_disparity_fit.png", dpi=160)
    plt.close(fig)


def _select_representative_blocks(rms: np.ndarray) -> list[tuple[str, int, int]]:
    valid = np.argwhere(np.isfinite(rms))
    if valid.size == 0:
        return []
    values = np.asarray([rms[bx, by] for bx, by in valid], dtype=np.float64)
    best = int(np.argmin(values))
    worst = int(np.argmax(values))
    median_value = float(np.median(values))
    median = int(np.argmin(np.abs(values - median_value)))
    picks = [("best", best), ("median", median), ("worst", worst)]
    out: list[tuple[str, int, int]] = []
    used: set[tuple[int, int]] = set()
    for label, idx in picks:
        bx, by = int(valid[idx, 0]), int(valid[idx, 1])
        if (bx, by) in used:
            continue
        out.append((label, bx, by))
        used.add((bx, by))
    return out


def _save_residual_summary(mat: dict[str, Any], payload: dict[str, Any], out: Path) -> None:
    plt, _Rectangle = _setup_matplotlib()
    rms = payload["rms"]
    p95 = payload["p95"]
    mean_vec = payload["mean_vec"]
    centers = np.asarray(mat["block_centers_xy"], dtype=np.float64)
    image_size = np.asarray(mat["image_size"]).reshape(-1)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    for ax, data, title in [(axes[0], rms.T, "Residual RMS"), (axes[1], p95.T, "Residual abs p95")]:
        im = ax.imshow(data, origin="upper", cmap="magma")
        ax.set_title(title)
        ax.set_xlabel("block x")
        ax.set_ylabel("block y")
        fig.colorbar(im, ax=ax, shrink=0.82)
    ax = axes[2]
    arrow_gain = 2400.0
    ax.set_title(f"Mean vector residual (x{arrow_gain:g})")
    ax.set_xlim(0, int(image_size[1]))
    ax.set_ylim(int(image_size[0]), 0)
    ax.set_aspect("equal", adjustable="box")
    ax.quiver(
        centers[:, :, 0].reshape(-1),
        centers[:, :, 1].reshape(-1),
        (mean_vec[:, :, 0] * arrow_gain).reshape(-1),
        (mean_vec[:, :, 1] * arrow_gain).reshape(-1),
        angles="xy",
        scale_units="xy",
        scale=1,
        color="#1f77b4",
    )
    _draw_block_grid(ax, image_size, np.asarray(mat["block_size"]).reshape(-1))
    fig.savefig(out / "03_residual_block_summary.png", dpi=180)
    plt.close(fig)


def _save_overall_residual_comparison(payload: dict[str, Any], out: Path) -> None:
    plt, _Rectangle = _setup_matplotlib()
    depth = np.asarray(payload["global_depths"], dtype=np.float64)
    pred = np.asarray(payload["global_preds"], dtype=np.float64)
    raw = np.asarray(payload["global_raw_residuals"], dtype=np.float64)
    corrected = np.asarray(payload["global_residuals"], dtype=np.float64)
    ok = np.isfinite(depth) & np.isfinite(pred) & np.isfinite(raw) & np.isfinite(corrected)
    depth = depth[ok]
    pred = pred[ok]
    raw = raw[ok]
    corrected = corrected[ok]
    raw_disp = pred + raw
    corrected_disp = pred + corrected
    rng = np.random.default_rng(23)
    if depth.size > 5000:
        keep = rng.choice(depth.size, size=5000, replace=False)
    else:
        keep = np.arange(depth.size)

    def binned_median(x: np.ndarray, y: np.ndarray, bins: int = 42) -> tuple[np.ndarray, np.ndarray]:
        edges = np.nanpercentile(x, np.linspace(1, 99, bins + 1))
        edges = np.unique(edges)
        if edges.size < 3:
            return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)
        centers: list[float] = []
        values: list[float] = []
        for lo_edge, hi_edge in zip(edges[:-1], edges[1:]):
            mask = (x >= lo_edge) & (x < hi_edge)
            if int(mask.sum()) < 16:
                continue
            centers.append(float(np.median(x[mask])))
            values.append(float(np.median(y[mask])))
        return np.asarray(centers, dtype=np.float64), np.asarray(values, dtype=np.float64)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    ax = axes[0, 0]
    lo, hi = np.nanpercentile(np.concatenate([raw, corrected]), [0.5, 99.5])
    bins = np.linspace(lo, hi, 90)
    ax.hist(raw, bins=bins, color="#7f7f7f", alpha=0.45, density=True, label=f"raw RMS={np.sqrt(np.mean(raw**2)):.3f}")
    ax.hist(corrected, bins=bins, color="#1f77b4", alpha=0.55, density=True, label=f"corner RMS={np.sqrt(np.mean(corrected**2)):.3f}")
    ax.axvline(0, color="#d62728", linewidth=1)
    ax.set_title("Overall residual distribution")
    ax.set_xlabel("residual")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.scatter(depth[keep], raw_disp[keep], s=2, alpha=0.10, color="#7f7f7f", label="raw")
    ax.scatter(depth[keep], corrected_disp[keep], s=2, alpha=0.14, color="#1f77b4", label="corner offset")
    for y, color, label, linewidth in [
        (pred, "#d62728", "model median", 1.6),
        (raw_disp, "#4d4d4d", "raw median", 1.1),
        (corrected_disp, "#1f77b4", "corrected median", 1.1),
    ]:
        xs, ys = binned_median(depth, y)
        if xs.size:
            ax.plot(xs, ys, color=color, linewidth=linewidth, label=label)
    ax.set_title("Overall norm disparity vs depth")
    ax.set_xlabel("depth")
    ax.set_ylabel("norm disparity")
    ax.legend(markerscale=4, fontsize=8)

    ax = axes[1, 0]
    ax.scatter(depth[keep], raw[keep], s=2, alpha=0.15, color="#7f7f7f", label="raw")
    xs, ys = binned_median(depth, raw)
    if xs.size:
        ax.plot(xs, ys, color="#4d4d4d", linewidth=1.3, label="raw median")
    ax.axhline(0, color="#d62728", linewidth=1)
    ax.set_title("Raw residual vs depth")
    ax.set_xlabel("depth")
    ax.set_ylabel("residual")
    ax.legend(markerscale=4, fontsize=8)

    ax = axes[1, 1]
    ax.scatter(depth[keep], corrected[keep], s=2, alpha=0.18, color="#1f77b4", label="corner offset")
    xs, ys = binned_median(depth, corrected)
    if xs.size:
        ax.plot(xs, ys, color="#1f77b4", linewidth=1.3, label="corrected median")
    ax.axhline(0, color="#d62728", linewidth=1)
    ax.set_title("Corrected residual vs depth")
    ax.set_xlabel("depth")
    ax.set_ylabel("residual")
    ax.legend(markerscale=4, fontsize=8)
    fig.savefig(out / "06_overall_residual_before_after.png", dpi=180)
    plt.close(fig)


def _save_fieldoffset_map(field_mat: dict[str, Any], photometric_mat: dict[str, Any] | None, out: Path) -> None:
    plt, _Rectangle = _setup_matplotlib()
    if photometric_mat is not None and "fieldoffset_corner_init" in photometric_mat:
        corner = np.asarray(photometric_mat["fieldoffset_corner_init"], dtype=np.float64)
        final = np.asarray(photometric_mat["fieldoffset"], dtype=np.float64)
        title_prefix = "Photometric final - corner init"
    else:
        corner = np.zeros_like(np.asarray(field_mat["fieldoffset"], dtype=np.float64))
        final = np.asarray(field_mat["fieldoffset"], dtype=np.float64)
        title_prefix = "Fieldoffset"
    diff = final - corner
    norm = np.linalg.norm(diff, axis=-1)
    mean_norm = np.nanmean(norm, axis=2)
    p95_norm = np.nanpercentile(norm, 95, axis=2)
    mean_vec = np.nanmean(diff, axis=2)
    centers = np.asarray(field_mat["block_centers_xy"], dtype=np.float64)
    image_size = np.asarray(field_mat["image_size"]).reshape(-1)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    for ax, data, title in [
        (axes[0], mean_norm.T, "Mean norm"),
        (axes[1], p95_norm.T, "P95 norm"),
    ]:
        im = ax.imshow(data, origin="upper", cmap="viridis")
        ax.set_title(f"{title_prefix}: {title}")
        ax.set_xlabel("block x")
        ax.set_ylabel("block y")
        fig.colorbar(im, ax=ax, shrink=0.82)
    ax = axes[2]
    arrow_gain = 2400.0
    ax.set_title(f"Mean xy delta (x{arrow_gain:g})")
    ax.set_xlim(0, int(image_size[1]))
    ax.set_ylim(int(image_size[0]), 0)
    ax.set_aspect("equal", adjustable="box")
    ax.quiver(
        centers[:, :, 0].reshape(-1),
        centers[:, :, 1].reshape(-1),
        (mean_vec[:, :, 0] * arrow_gain).reshape(-1),
        (mean_vec[:, :, 1] * arrow_gain).reshape(-1),
        angles="xy",
        scale_units="xy",
        scale=1,
        color="#2ca02c",
    )
    _draw_block_grid(ax, image_size, np.asarray(field_mat["block_size"]).reshape(-1))
    fig.savefig(out / "04_fieldoffset_corner_vs_photometric.png", dpi=180)
    plt.close(fig)


def _save_outlier_topk(mat: dict[str, Any], payload: dict[str, Any], out: Path, top_k: int) -> None:
    plt, _Rectangle = _setup_matplotlib()
    records = sorted(payload["records"], key=lambda item: abs(item[-1]), reverse=True)[:top_k]
    image_size = np.asarray(mat["image_size"]).reshape(-1)
    block_size = np.asarray(mat["block_size"]).reshape(-1)
    impts = payload["impts"]
    center = payload["center_local"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    ax = axes[0]
    ax.scatter(impts[:, 0, center], impts[:, 1, center], s=3, color="#c7c7c7", alpha=0.4)
    _draw_block_grid(ax, image_size, block_size)
    if records:
        xs = [item[5] for item in records]
        ys = [item[6] for item in records]
        colors = [abs(item[-1]) for item in records]
        sc = ax.scatter(xs, ys, s=38, c=colors, cmap="Reds", edgecolor="black", linewidth=0.4)
        for rank, item in enumerate(records, start=1):
            ax.text(item[5] + 4, item[6] + 4, str(rank), fontsize=8, color="black")
        fig.colorbar(sc, ax=ax, shrink=0.75, label="abs residual")
    ax.set_title("Top residual point locations")
    ax.set_xlim(0, int(image_size[1]))
    ax.set_ylim(int(image_size[0]), 0)
    ax.set_aspect("equal", adjustable="box")

    ax = axes[1]
    ax.axis("off")
    lines = ["rank  block  view  depth  uv(v,u)  residual"]
    for rank, item in enumerate(records, start=1):
        _point, bx, by, viewidx, depth, _x, _y, uv_v, uv_u, residual = item
        lines.append(f"{rank:>2}    ({bx},{by})  {viewidx:>3}  {depth:7.1f}  ({uv_v:>4.1f},{uv_u:>4.1f})  {residual:+.4f}")
    ax.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=10)
    ax.set_title("Top-K outlier records")
    fig.savefig(out / "05_outlier_topk.png", dpi=180)
    plt.close(fig)


def generate_field_diagnostics(
    field_mat_path: Path,
    output_dir: Path,
    photometric_mat_path: Path | None = None,
    top_k: int = 12,
) -> dict[str, Any]:
    field_mat_path = Path(field_mat_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    field_mat = loadmat(field_mat_path)
    photometric_mat = None
    if photometric_mat_path is not None and Path(photometric_mat_path).exists():
        photometric_mat = loadmat(photometric_mat_path)

    payload = _compute_residual_payload(field_mat)
    _save_corner_coverage(field_mat, payload, output_dir)
    _save_depth_disparity_fit(field_mat, payload, output_dir)
    _save_residual_summary(field_mat, payload, output_dir)
    _save_fieldoffset_map(field_mat, photometric_mat, output_dir)
    _save_outlier_topk(field_mat, payload, output_dir, top_k)
    _save_overall_residual_comparison(payload, output_dir)

    result = {
        "field_mat": str(field_mat_path),
        "photometric_mat": str(photometric_mat_path) if photometric_mat_path is not None else None,
        "output_dir": str(output_dir),
        "pngs": [
            "01_corner_detection_coverage.png",
            "02_depth_disparity_fit.png",
            "03_residual_block_summary.png",
            "04_fieldoffset_corner_vs_photometric.png",
            "05_outlier_topk.png",
            "06_overall_residual_before_after.png",
        ],
        "raw_residual_rms_mean": float(np.nanmean(payload["raw_rms"])),
        "residual_rms_mean": float(np.nanmean(payload["rms"])),
        "raw_residual_p95_mean": float(np.nanmean(payload["raw_p95"])),
        "residual_p95_mean": float(np.nanmean(payload["p95"])),
        "top_abs_residual": float(max((abs(item[-1]) for item in payload["records"]), default=float("nan"))),
    }
    (output_dir / "field_diagnostics_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
