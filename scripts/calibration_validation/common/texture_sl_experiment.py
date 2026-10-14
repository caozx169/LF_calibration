"""Held-out character-texture/SL field comparison on fixed historical geometry.

This is a new sparse, native-resolution comparison, not a reproduction of the
old full-image alternating a/(Z+b)+c solver. Source and production assets are
read-only. Canonical delta is side XY minus center XY; field is subtracted from
that observed delta. A side-image query is therefore center + D*uv + field.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT

import argparse
import csv
import gc
import json
import time
from pathlib import Path

import numpy as np
import tifffile
import torch
import torch.nn.functional as F
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[3]
DEFAULT_OUT = RUNS_ROOT / 'calibration/20261009_texture_sl_e37'


def field_query(field, xy, shape_hw):
    """field[V,2,ny,nx], xy[N,V,P,2] -> [N,V,P,2]."""
    height, width = shape_hw
    n, v, p, _ = xy.shape
    grid = xy.clone()
    grid[..., 0] = grid[..., 0] * (2.0 / (width - 1)) - 1
    grid[..., 1] = grid[..., 1] * (2.0 / (height - 1)) - 1
    grid = grid.permute(1, 0, 2, 3).reshape(v, n, p, 2)
    sampled = F.grid_sample(field, grid, align_corners=True, padding_mode="border")
    return sampled.permute(2, 0, 3, 1)


def image_query(images, xy, shape_hw):
    n, v, p, _ = xy.shape
    h, w = shape_hw
    grid = xy.clone()
    grid[..., 0] = grid[..., 0] * (2.0 / (w - 1)) - 1
    grid[..., 1] = grid[..., 1] * (2.0 / (h - 1)) - 1
    return F.grid_sample(images.reshape(n * v, 1, h, w),
                         grid.reshape(n * v, 1, p, 2), align_corners=True,
                         padding_mode="border").reshape(n, v, p)


def sampled_images(data, field, a, c):
    d = a / data["z"] + c
    base = data["xy"][:, None] + d[:, None, :, None] * data["uv"][None, :, None]
    # Two fixed-point steps evaluate the corner-defined field at the side
    # endpoint. All compared methods use the same convention and interpolation.
    query = base + field_query(field, base, data["shape_hw"])
    query = base + field_query(field, query, data["shape_hw"])
    if "image_indices" in data:
        # Explicit file-backed CPU training: select source-frame views without
        # copying whole training images. Each query uses the same native
        # grid_sample function and all original pixels/points.
        sampled = torch.cat([image_query(data["images"][index:index+1], query[i:i+1], data["shape_hw"])
                             for i, index in enumerate(data["image_indices"])], dim=0)
    else:
        sampled = image_query(data["images"], query, data["shape_hw"])
    return sampled, query


def photo_scores(sampled, ref, valid):
    """Per-image/view scores; affine luminance is a nuisance, not a geometry fit."""
    mask = valid[:, None].to(sampled.dtype)
    count = mask.sum(-1).clamp_min(1)
    r = ref[:, None]
    sm = (sampled * mask).sum(-1) / count
    rm = (r * mask).sum(-1) / count
    sc = (sampled - sm[..., None]) * mask
    rc = (r - rm[..., None]) * mask
    alpha = (sc * rc).sum(-1) / (rc.square().sum(-1) + 1e-8)
    beta = sm - alpha * rm
    residual = sampled - alpha[..., None] * r - beta[..., None]
    charbonnier = ((torch.sqrt(residual.square() + 1e-6) - .001) * mask).sum(-1) / count
    l1 = (residual.abs() * mask).sum(-1) / count
    raw_l1 = ((sampled - r).abs() * mask).sum(-1) / count
    ncc = (sc * rc).sum(-1) / torch.sqrt(sc.square().sum(-1) * rc.square().sum(-1) + 1e-12)
    return {"charbonnier": charbonnier, "affine_l1": l1, "raw_l1": raw_l1,
            "ncc": ncc, "gain": alpha, "bias": beta}


def regularizer(delta):
    smooth = (delta[:, :, 1:] - delta[:, :, :-1]).square().mean()
    smooth = smooth + (delta[:, :, :, 1:] - delta[:, :, :, :-1]).square().mean()
    return 1e-4 * (delta.square().mean() + smooth)


def corner_geometry(packet, train_mask, device):
    uv = torch.as_tensor(packet["uv_vu"][:, ::-1].copy(), dtype=torch.float32, device=device)
    center = torch.as_tensor(packet["center_xy"][train_mask], dtype=torch.float32, device=device)
    side = torch.as_tensor(packet["side_xy"][:, train_mask], dtype=torch.float32, device=device)
    z = torch.as_tensor(packet["depth_mm"][train_mask], dtype=torch.float32, device=device)
    valid = torch.as_tensor(packet["valid"][:, train_mask], dtype=torch.bool, device=device)
    return {"uv": uv, "side": side, "delta": side-center[None], "z": z,
            "valid": valid, "shape_hw": packet["image_shape_hw"]}


def geometry_loss(field, geometry, a, c):
    offset = field_query(field, geometry["side"][None], geometry["shape_hw"])[0]
    uv = geometry["uv"]
    residual = geometry["delta"] - offset - (a/geometry["z"]+c)[None, :, None]*uv[:, None]
    l2 = uv.square().sum(-1)
    along = (residual*uv[:, None]).sum(-1)/l2[:, None]
    unit_perp = torch.stack([-uv[:, 1], uv[:, 0]], -1)/l2.sqrt()[:, None]
    transverse = (residual*unit_perp[:, None]).sum(-1)
    mask = geometry["valid"]
    return (torch.sqrt(along[mask].square()+1e-6)-.001).mean() + \
           (torch.sqrt(transverse[mask].square()+1e-6)-.001).mean()


def optimize_field(data, train_indices, initial, a, c, iterations=160, lr=.035,
                   geometry=None, photo_weight=1., corner_weight=0.):
    """No held-out data enters objective, parameter choice or early stopping."""
    start = torch.as_tensor(initial, dtype=torch.float32, device=data["images"].device)
    delta = torch.zeros_like(start, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=lr)
    history = []
    best_loss = float("inf")
    best = start.detach().clone()
    train = torch.as_tensor(train_indices, dtype=torch.long, device=delta.device)
    for step in range(iterations):
        photometric = delta.new_tensor(0.)
        if photo_weight:
            sampled, _ = sampled_images(data, start + delta, a, c)
            score = photo_scores(sampled, data["ref"], data["valid"])
            photometric = score["charbonnier"][train].mean()
        geometric = geometry_loss(start+delta, geometry, a, c) if geometry is not None else delta.new_tensor(0.)
        loss = photo_weight*photometric + corner_weight*geometric + regularizer(delta)
        value = float(loss.detach())
        if value < best_loss:
            best_loss = value
            best = (start + delta).detach().clone()
        if step % 20 == 0 or step == iterations - 1:
            history.append({"iteration": step, "objective": value,
                            "photo": float(photometric.detach()), "geometry": float(geometric.detach()),
                            "delta_rms_px": float(delta.detach().square().mean().sqrt())})
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            delta.clamp_(-3, 3)
    return best.cpu().numpy(), {"training_objective": best_loss, "history": history,
                              "max_delta_px": float(np.max(np.abs(best.cpu().numpy() - initial)))}


def read_stack(path):
    array = tifffile.imread(path).astype(np.float32)
    if array.max() > 2:
        # These old selected stacks are already float [0,1]. Other encodings
        # need an explicit source-specific conversion, not a guessed divisor.
        raise ValueError(f"Expected retained float [0,1] characterboard stack: {path}")
    return array


def prepare_data(frames, uv_vu, center_page, depth_mode="raw", points_per_cell=256,
                 seed=37, device="cuda"):
    rng = np.random.default_rng(seed)
    side_pages = np.flatnonzero(np.linalg.norm(uv_vu, axis=1) > 0)
    records, stacks = [], []
    max_points = 12 * points_per_cell
    h, w = frames[0]["shape_hw"]
    for frame in frames:
        stack = read_stack(frame["views_path"])
        if tuple(stack.shape[1:]) != (h, w):
            raise ValueError("Mixed native image sizes in one optical batch")
        center = stack[center_page]
        raw = tifffile.imread(frame["depth_raw_path"]).astype(np.float32)
        fill = tifffile.imread(frame["depth_fill_path"]).astype(np.float32)
        z = raw if depth_mode == "raw" else fill
        positive = np.isfinite(z) & (z > 0)
        # Filled depth is used only to avoid discontinuities. The primary raw
        # support still samples Z exclusively from positive, unfilled pixels.
        fill_ok = np.isfinite(fill) & (fill > 0)
        fill_clean = np.where(fill_ok, fill, np.median(fill[fill_ok]))
        zy, zx = np.gradient(fill_clean)
        gy, gx = np.gradient(center)
        gradient = np.hypot(gx, gy)
        mask = positive & (np.hypot(zx, zy) < 20) & (center > .03) & (center < .97)
        mask[:32] = mask[-32:] = False
        mask[:, :32] = mask[:, -32:] = False
        threshold = np.percentile(gradient[mask], 75)
        mask &= gradient >= threshold
        selected = []
        cell_counts = []
        for iy in range(3):
            for ix in range(4):
                y0, y1 = round(iy * h / 3), round((iy + 1) * h / 3)
                x0, x1 = round(ix * w / 4), round((ix + 1) * w / 4)
                yy, xx = np.where(mask[y0:y1, x0:x1])
                n = min(points_per_cell, len(xx))
                pick = rng.choice(len(xx), n, replace=False)
                selected.append(np.stack([xx[pick] + x0, yy[pick] + y0], -1))
                cell_counts.append(n)
        xy = np.concatenate(selected).astype(np.float32)
        if not len(xy):
            raise ValueError(f"No eligible texture pixels: {frame['key']}")
        xi, yi = xy.astype(np.int64).T
        zz, rr = z[yi, xi], center[yi, xi]
        n = len(xy)
        pad = max_points - n
        records.append({"key": frame["key"], "xy": np.pad(xy, ((0, pad), (0, 0))),
                        "z": np.pad(zz, (0, pad), constant_values=float(np.median(zz))),
                        "ref": np.pad(rr, (0, pad)), "valid": np.arange(max_points) < n,
                        "n": n, "cell_counts": cell_counts,
                        "z_median_mm": float(np.median(zz)),
                        "raw_support_fraction": float(np.mean(np.isfinite(raw) & (raw > 0))),
                        "fill_support_fraction": float(np.mean(fill_ok))})
        stacks.append(torch.as_tensor(stack[side_pages].copy(), device=device))
        print(f"prepared {frame['dataset']} {frame['key']} points={n} raw={records[-1]['raw_support_fraction']:.3f}", flush=True)
    data = {name: torch.as_tensor(np.stack([r[name] for r in records]), device=device)
            for name in ["xy", "z", "ref", "valid"]}
    data.update({"images": torch.stack(stacks), "uv": torch.as_tensor(uv_vu[side_pages, ::-1].copy(),
                                                                 dtype=torch.float32, device=device),
                 "shape_hw": (h, w), "records": records, "side_pages": side_pages})
    del stacks
    return data


def score_method(data, field, a, c):
    with torch.no_grad():
        tensor = torch.as_tensor(field, dtype=torch.float32, device=data["images"].device)
        sampled, query = sampled_images(data, tensor, a, c)
        scores = photo_scores(sampled, data["ref"], data["valid"])
        h, w = data["shape_hw"]
        inside = (query[..., 0] >= 1) & (query[..., 0] <= w - 2) & (query[..., 1] >= 1) & (query[..., 1] <= h - 2)
        scores["query_coverage"] = (inside & data["valid"][:, None]).sum(-1) / data["valid"].sum(-1)[:, None]
        return {k: v.mean(-1).cpu().numpy() for k, v in scores.items()}


def synthetic_anchor(device):
    h, w = 128, 160
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    def scene(x, y):
        return .5 + .18 * np.sin(.21 * x + .07 * y) + .16 * np.cos(.13 * y - .05 * x) + .1 * np.sin(.09 * x - .17 * y)
    true = np.array([.6, -.4], dtype=np.float32)
    center = scene(xx, yy)
    side = scene(xx - true[0], yy - true[1])
    xy = np.stack([xx[10:-10:3, 10:-10:3].ravel(), yy[10:-10:3, 10:-10:3].ravel()], -1)
    n = len(xy)
    data = {"images": torch.as_tensor(side[None, None], device=device),
            "xy": torch.as_tensor(xy[None], device=device),
            "z": torch.ones((1, n), device=device),
            "ref": torch.as_tensor(scene(xy[:, 0], xy[:, 1])[None], device=device),
            "valid": torch.ones((1, n), dtype=torch.bool, device=device),
            "uv": torch.as_tensor([[1., 0.]], device=device), "shape_hw": (h, w)}
    initial = np.zeros((1, 2, 3, 4), dtype=np.float32)
    fit, trace = optimize_field(data, [0], initial, 0., 0., iterations=180)
    recovered = fit.mean((2, 3))[0]
    zero = score_method(data, initial, 0., 0.)
    final = score_method(data, fit, 0., 0.)
    result = {"true_xy_px": true.tolist(), "recovered_mean_xy_px": recovered.tolist(),
              "max_component_error_px": float(np.max(np.abs(recovered - true))),
              "zero_affine_l1": float(zero["affine_l1"][0]),
              "fit_affine_l1": float(final["affine_l1"][0])}
    if result["max_component_error_px"] > .03 or result["fit_affine_l1"] >= result["zero_affine_l1"]:
        raise AssertionError(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_OUT / "inputs/manifest.json")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--datasets", nargs="+", default=["20241013", "20241111", "20241126"])
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--iterations", type=int, default=160)
    parser.add_argument("--depth-mode", choices=["raw", "fill"], default="raw")
    parser.add_argument("--points-per-cell", type=int, default=256)
    parser.add_argument("--anchor-only", action="store_true")
    parser.add_argument("--joint-extension", action="store_true",
                        help="Add original-style geometry+photo and matched geometry-only control to existing fold fits")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.5)
    anchor = synthetic_anchor(device)
    (args.out / "texture_optimizer_anchor.json").write_text(json.dumps(anchor, indent=2), encoding="utf-8")
    print(json.dumps({"synthetic_anchor": anchor}), flush=True)
    if args.anchor_only:
        return
    from scripts.calibration_validation.common.texture_sl_corner_bridge import fit_global_curve, fit_corner_calibration, evaluate_corner_calibration
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    frames_all = manifest["frames"]
    output = args.out / ("comparison_" + args.depth_mode)
    output.mkdir(exist_ok=True)
    protocol = {"geometry": "fixed stored historical K/T/projected SL, conditional observer/field comparison",
                "fold": "numeric original image or corner pose index modulo five; texture and corner rosters independent",
                "curve": "train-only no-field corner A/Z+C, b=0; same A/C for all compared fields",
                "grid_hw": [3, 4], "interpolation": "bilinear endpoint grid, align_corners=True; two endpoint iterations for image sampling",
                "photo": "affine nuisance Charbonnier, native image resolution, raw SL support primary",
            "iterations": args.iterations, "points_per_cell": args.points_per_cell,
                "fine_texture_grid_hw": [13, 19],
                "fine_grid": "nested bilinear grid, corner field initialization is preserved exactly; additional texture flexibility, not identified optical aberration",
                "regularization": "1e-4 delta magnitude + 1e-4 grid gradient squared, delta clamp +/-3 px",
                "legacy_saved_warps": "all-frame diagnostic only, excluded from this held-out ranking",
                "synthetic_anchor": anchor}
    if args.joint_extension:
        protocol["joint"] = "photo + 5*(along-D L1 + transverse-pixel L1), Charbonnier epsilon .001; matched geometry-only control; same frozen A/C; no historical full-image/b refit claim"
    (output / ("protocol_joint_extension.json" if args.joint_extension else "protocol.json")).write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    rows, corner_rows, fits = [], [], []
    for dataset in args.datasets:
        began = time.time()
        frames = [r for r in frames_all if r["dataset"] == dataset]
        frames.sort(key=lambda r: int(r["key"].rsplit("/", 1)[-1]))
        packet_path = args.manifest.parent / dataset / "corner_packet.npz"
        packet = dict(np.load(packet_path, allow_pickle=False))
        uv = np.asarray(frames[0]["uv_offsets_vu"], dtype=np.float32)
        data = prepare_data(frames, uv, int(frames[0]["center_page_zero"]), args.depth_mode,
                            args.points_per_cell, device=device)
        sample_out = output / dataset
        sample_out.mkdir(exist_ok=True)
        np.savez_compressed(sample_out / "sample_support.npz", **{
            k: data[k].cpu().numpy() for k in ["xy", "z", "ref", "valid"]})
        noncenter = data["side_pages"]
        # Packet may include or omit its zero-baseline center; reorder by exact
        # angular offsets, never assume identical stored page order.
        packet_uv = np.asarray(packet["uv_vu"])
        order = [np.flatnonzero(np.all(packet_uv == uv[p], axis=1))[0] for p in noncenter]
        packet = dict(packet)
        packet["side_xy"] = packet["side_xy"][order]
        packet["valid"] = packet["valid"][order]
        packet["uv_vu"] = packet["uv_vu"][order]
        pose = packet["corner_frame_index"]
        pose_ids = np.unique(pose)
        pose_fold = {int(value): index % 5 for index, value in enumerate(pose_ids)}
        for fold in args.folds:
            train_corner = np.array([pose_fold[int(p)] != fold for p in pose])
            test_corner = ~train_corner
            train_images = [i for i in range(len(frames)) if i % 5 != fold]
            test_images = [i for i in range(len(frames)) if i % 5 == fold]
            fold_out = output / dataset / f"fold{fold}"
            if args.joint_extension:
                previous = dict(np.load(fold_out / "fits.npz"))
                a, c = float(previous["a"]), float(previous["c"])
                geometry = corner_geometry(packet, train_corner, data["images"].device)
                fields, traces = {}, {}
                for method, photo_weight in [("corner_geometry_l1", 0.), ("corner_joint", 1.)]:
                    fields[method], traces[method] = optimize_field(data, train_images, previous["corner_vector"], a, c,
                         args.iterations, geometry=geometry, photo_weight=photo_weight, corner_weight=5.)
            else:
                global_fit = fit_global_curve(packet, train_corner)
                a, c = float(global_fit["A"]), float(global_fit["C"])
                scalar = fit_corner_calibration(packet, train_corner, field_mode="scalar", fixed_curve=(a, c))
                vector = fit_corner_calibration(packet, train_corner, field_mode="vector", fixed_curve=(a, c))
                fields = {"raw": np.zeros_like(vector["field"]), "corner_scalar": scalar["field"],
                          "corner_vector": vector["field"]}
                traces = {}
                for name, start in [("texture_zero", fields["raw"]), ("corner_texture", fields["corner_vector"])]:
                    fields[name], traces[name] = optimize_field(data, train_images, start, a, c, args.iterations)
                fine_start = F.interpolate(torch.as_tensor(fields["corner_vector"], dtype=torch.float32),
                                           size=(13, 19), mode="bilinear", align_corners=True).numpy()
                fields["corner_texture_fine"], traces["corner_texture_fine"] = optimize_field(
                    data, train_images, fine_start, a, c, args.iterations)
            fold_out.mkdir(parents=True, exist_ok=True)
            if args.joint_extension:
                previous.update(fields)
                np.savez_compressed(fold_out / "fits.npz", **previous)
            else:
                np.savez_compressed(fold_out / "fits.npz", a=a, c=c, **fields)
            fit_info = {"dataset": dataset, "fold": fold, "a": a, "c": c,
                        "train_texture_keys": [frames[i]["key"] for i in train_images],
                        "test_texture_keys": [frames[i]["key"] for i in test_images],
                        "train_corner_poses": np.unique(pose[train_corner]).tolist(),
                        "test_corner_poses": np.unique(pose[test_corner]).tolist(), "traces": traces}
            (fold_out / ("fit_info_joint.json" if args.joint_extension else "fit_info.json")).write_text(json.dumps(fit_info, indent=2), encoding="utf-8")
            fits.append({k: fit_info[k] for k in ["dataset", "fold", "a", "c"]})
            evaluations = {}
            for method, field in fields.items():
                scores = score_method(data, field, a, c)
                for i in test_images:
                    record = data["records"][i]
                    rows.append({"dataset": dataset, "fold": fold, "key": record["key"], "method": method,
                                 "points": record["n"], "z_median_mm": record["z_median_mm"],
                                 **{k: float(v[i]) for k, v in scores.items()}})
                model = {"A": a, "C": c, "raw_A": a, "raw_C": c,
                         "field": field, "image_shape_hw": packet["image_shape_hw"],
                         "uv_vu": packet["uv_vu"], "frame_binding_status": str(packet["frame_binding_status"])}
                evaluation = evaluate_corner_calibration(packet, model, test_corner)
                evaluations[method] = evaluation
            common_corner = test_corner & np.isfinite(packet["depth_mm"]) & (packet["depth_mm"] > 0)
            for evaluation in evaluations.values():
                common_corner &= np.isfinite(evaluation["states"]["field"]["predicted_depth_mm"])
            for method, evaluation in evaluations.items():
                for row in evaluation["per_frame"]:
                    if row["state"] == "field":
                        shared = common_corner & (pose == row["frame_index"])
                        errors = evaluation["states"]["field"]["predicted_depth_mm"] - packet["depth_mm"]
                        corner_rows.append({"dataset": dataset, "fold": fold, "method": method,
                                            "depth_mae_mm": float(np.mean(np.abs(errors[shared]))) if shared.any() else None,
                                            "common_points_all_methods": int(shared.sum()), **row})
            print(f"completed {dataset} fold={fold} elapsed={time.time()-began:.1f}s", flush=True)
            write_rows(output / ("per_texture_frame_joint.csv" if args.joint_extension else "per_texture_frame.csv"), rows)
            write_rows(output / ("per_corner_frame_joint.csv" if args.joint_extension else "per_corner_frame.csv"), corner_rows)
        del data
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    if args.joint_extension:
        print("Joint extension completed; metrics saved in *_joint.csv; original comparison preserved.", flush=True)
        return
    summary = {"protocol": protocol, "fits": fits, "photo": summarize(rows, "affine_l1"),
               "corner": summarize(corner_rows, "depth_mae_mm")}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, metric):
    result = []
    for dataset in sorted({r["dataset"] for r in rows}):
        selected = [r for r in rows if r["dataset"] == dataset]
        # Each pose/image is evaluated once in the full five-fold run.
        key_field = "key" if "key" in selected[0] else "frame_index"
        baseline = {r[key_field]: r[metric] for r in selected if r["method"] == "raw"}
        for method in sorted({r["method"] for r in selected}):
            subset = [r for r in selected if r["method"] == method]
            values = np.array([r[metric] for r in subset])
            difference = values - np.array([baseline[r[key_field]] for r in subset])
            p = 1. if np.all(difference == 0) else float(wilcoxon(difference).pvalue)
            result.append({"dataset": dataset, "method": method, "metric": metric, "n": len(subset),
                           "mean": float(values.mean()), "median": float(np.median(values)),
                           "mean_minus_raw": float(difference.mean()),
                           "wins_vs_raw": int(np.sum(difference < 0)), "paired_p": p})
    return result


if __name__ == "__main__":
    main()
