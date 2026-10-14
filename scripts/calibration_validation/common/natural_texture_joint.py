"""E38 train-only natural-texture/corner joint A/Z+C and native XY field.

The SL projection/K/T are fixed inputs. This solver optimizes a conditional
curve and field, not the reference geometry or an independently certified Z.
Canonical delta is side-minus-center; the field is evaluated at side endpoints.
Photo and geometry are each averaged by source frame before weighting them.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.calibration_validation.common.texture_sl_experiment import (
    field_query, sampled_images, geometry_loss, corner_geometry, photo_scores,
)
from scripts.calibration_validation.common.texture_sl_corner_bridge import load_packet, sample_field


DEFAULT_OUT = RUNS_ROOT / 'calibration/20261009_natural_texture_e38/solver'


def _align_packet_and_initial(data, packet, initial_fit):
    """Match views by actual UV values; omit the zero-baseline center."""
    packet = load_packet(packet)
    uv_xy = np.asarray(data["uv"].detach().cpu(), dtype=float)
    if uv_xy.ndim != 2 or uv_xy.shape[1] != 2 or np.any(np.sum(uv_xy**2, axis=1) == 0):
        raise ValueError("data.uv must contain nonzero native XY angular offsets")
    uv_vu = uv_xy[:, ::-1]
    source_uv = np.asarray(packet["uv_vu"], dtype=float)
    order = []
    for uv in uv_vu:
        match = np.flatnonzero(np.all(source_uv == uv, axis=1))
        if len(match) != 1:
            raise ValueError(f"Packet has no unique view for UV {uv}")
        order.append(int(match[0]))
    aligned = dict(packet)
    aligned["side_xy"] = packet["side_xy"][order]
    aligned["valid"] = packet["valid"][order]
    aligned["uv_vu"] = source_uv[order]
    shape = tuple(int(v) for v in packet["image_shape_hw"])
    if tuple(int(v) for v in data["shape_hw"]) != shape:
        raise ValueError("Photo and corner inputs must share the native image shape")
    field = np.asarray(initial_fit["field"], dtype=np.float32)
    fit_uv = np.asarray(initial_fit.get("uv_vu", source_uv), dtype=float)
    if field.ndim != 4 or field.shape[1] != 2 or field.shape[2] < 2 or field.shape[3] < 2:
        raise ValueError("initial_fit.field must have shape [V,2,ny,nx], both grid axes >= 2")
    if len(fit_uv) != len(field):
        # If callers intentionally supplied a noncenter field without fit UV,
        # its view order must already be the photo order.
        if "uv_vu" not in initial_fit and len(field) == len(uv_xy):
            fit_uv = uv_vu
        else:
            raise ValueError("Initial field/UV view count mismatch")
    field_order = []
    for uv in uv_vu:
        match = np.flatnonzero(np.all(fit_uv == uv, axis=1))
        if len(match) != 1:
            raise ValueError(f"Initial field has no unique view for UV {uv}")
        field_order.append(int(match[0]))
    field = field[field_order].copy()
    if not np.isfinite(field).all():
        raise ValueError("Initial field contains nonfinite values")
    return aligned, field


def _training_geometry(packet, train_mask, device):
    mask = np.asarray(train_mask, dtype=bool)
    n = len(packet["depth_mm"])
    if mask.shape != (n,):
        raise ValueError("train_corner_mask must be one boolean per packet point")
    if "corner_frame_index" not in packet:
        raise ValueError("Frame identities are required for per-frame geometry weighting")
    frame_id = np.asarray(packet["corner_frame_index"])
    z = np.asarray(packet["depth_mm"])
    center = np.asarray(packet["center_xy"])
    side = np.asarray(packet["side_xy"])
    h, w = packet["image_shape_hw"]
    center_ok = np.isfinite(center).all(-1) & (center[:, 0] >= 0) & (center[:, 0] <= w-1) \
        & (center[:, 1] >= 0) & (center[:, 1] <= h-1)
    point_ok = mask & center_ok & np.isfinite(z) & (z > 0)
    side_ok = np.isfinite(side).all(-1) & (side[..., 0] >= 0) & (side[..., 0] <= w-1) \
        & (side[..., 1] >= 0) & (side[..., 1] <= h-1)
    valid = np.asarray(packet["valid"], dtype=bool) & side_ok & point_ok[None]
    groups, records = [], []
    for fid in np.unique(frame_id[mask]):
        selected = point_ok & (frame_id == fid) & np.any(valid, axis=0)
        record = dict(frame_index=int(fid), requested_points=int(np.sum(mask & (frame_id == fid))),
                      used_points=int(selected.sum()), valid_pairs=int(valid[:, selected].sum()))
        records.append(record)
        if not selected.any():
            continue
        safe = dict(packet)
        safe["valid"] = valid
        safe["side_xy"] = side.copy()
        # Invalid view/point pairs cannot inject NaNs into autograd before the
        # fixed validity mask is applied. Their replacement is never scored.
        safe["side_xy"][:, selected] = np.where(
            valid[:, selected, None], side[:, selected], center[selected][None])
        geometry = corner_geometry(safe, selected, device)
        geometry["frame_index"] = int(fid)
        groups.append(geometry)
    if not groups:
        raise ValueError("No valid training corner frame for curve/field gauge")
    return groups, records


def _training_photo(data, indices):
    """Select training frames *before* image queries/nuisance estimation."""
    device = data["images"].device
    indices = np.asarray(indices, dtype=np.int64)
    n = len(data["images"])
    if indices.ndim != 1 or len(np.unique(indices)) != len(indices) or \
            not len(indices) or np.any(indices < 0) or np.any(indices >= n):
        raise ValueError("train_indices must be unique existing photo frame indices")
    take = torch.as_tensor(indices, dtype=torch.long, device=device)
    train = {key: data[key].index_select(0, take) for key in ["xy", "z", "ref", "valid"]}
    if data.get("images_file_backed", False):
        train["images"] = data["images"]
        train["image_indices"] = indices.tolist()
        finite_images = all(bool(torch.isfinite(data["images"][i]).all()) for i in indices)
    else:
        train["images"] = data["images"].index_select(0, take)
        finite_images = bool(torch.isfinite(train["images"]).all())
    train.update(uv=data["uv"], shape_hw=data["shape_hw"])
    valid = train["valid"].bool()
    finite = torch.isfinite(train["xy"]).all(-1) & torch.isfinite(train["z"]) \
        & (train["z"] > 0) & torch.isfinite(train["ref"])
    if torch.any(valid & ~finite):
        raise ValueError("A requested valid training photo pixel has invalid XY/Z/intensity")
    if torch.any(valid.sum(-1) == 0):
        raise ValueError("A requested training photo frame has no valid fixed support")
    if not finite_images:
        raise ValueError("Training images contain nonfinite intensities")
    train["valid"] = valid
    train["xy"] = torch.where(valid[..., None], train["xy"], torch.zeros_like(train["xy"]))
    train["ref"] = torch.where(valid, train["ref"], torch.zeros_like(train["ref"]))
    train["z"] = torch.where(valid, train["z"], torch.ones_like(train["z"]))
    if "photo_group_ids" in data:
        source_groups = data["photo_group_ids"]
        if torch.is_tensor(source_groups):
            source_groups = source_groups.detach().cpu().numpy()
        source_groups = np.asarray(source_groups)
        if source_groups.shape != (n,):
            raise ValueError("photo_group_ids must contain one source-group ID per photo frame")
        keys, inverse = np.unique(source_groups[indices], return_inverse=True)
        train["group_ids"] = torch.as_tensor(inverse, dtype=torch.long, device=device)
        train["group_keys"] = keys.tolist()
    return train, indices


def _photo_frame_reduce(values, photo):
    """Mean within each requested source group, then equal group weights."""
    if "group_ids" not in photo:
        return values.mean()
    return torch.stack([values[photo["group_ids"] == i].mean()
                        for i in range(len(photo["group_keys"]))]).mean()


def projected_training_field_mean(field, geometry_frames):
    """Differentiable gauge: equal frame means of valid pair projections."""
    means = []
    for geometry in geometry_frames:
        offset = field_query(field, geometry["side"][None], geometry["shape_hw"])[0]
        uv = geometry["uv"]
        along = (offset * uv[:, None]).sum(-1) / uv.square().sum(-1)[:, None]
        means.append(along[geometry["valid"]].mean())
    return torch.stack(means).mean()


def canonicalize_curve_field(field, a, c, geometry_frames, optimize_curve=True):
    """Choose a joint C/field representative without changing any prediction.

    An externally fixed curve is returned unchanged, with no field constraint.
    For a joint curve, F' = F-g*uv and C' = C+g, with g calculated from training
    corners only. This operation stays in the autograd graph.
    """
    if not optimize_curve:
        return a, c, field, field.new_zeros(())
    g = projected_training_field_mean(field, geometry_frames)
    uv = geometry_frames[0]["uv"]
    return a, c + g, field - g * uv[:, :, None, None], g


def _curve_conditioning(geometry, photo, geometry_weight, photo_weight):
    """Use only active training objectives; weights are equal within a frame."""
    rows = []
    if geometry_weight > 0:
        for frame in geometry:
            pair_z = frame["z"][None].expand_as(frame["valid"])[frame["valid"]]
            rows.append((1000.0 / pair_z).detach().cpu().double().numpy())
    if photo_weight > 0:
        for z, valid in zip(photo["z"], photo["valid"]):
            rows.append((1000.0 / z[valid]).detach().cpu().double().numpy())
    if not rows:
        raise ValueError("At least one of geometry_weight/photo_weight must be positive")
    weights = [np.full(len(row), 1.0 / (len(rows) * len(row))) for row in rows]
    x, weights = np.concatenate(rows), np.concatenate(weights)
    mu = float(np.sum(weights * x))
    std = float(np.sqrt(np.sum(weights * (x-mu)**2)))
    # Exact-plane support does not identify a unique A/C. A floor makes the
    # parameterization finite, without claiming to repair the rank deficiency.
    scale = max(std, 1e-3)
    design = np.stack([x, np.ones_like(x)], -1) * np.sqrt(weights[:, None])
    singular = np.linalg.svd(design, compute_uv=False)
    rank = int(np.sum(singular > singular[0]*1e-10))
    condition = float(singular[0]/singular[-1]) if singular[-1] > singular[0]*1e-14 else None
    return dict(invz_mean_1000_per_mm=mu, invz_std_1000_per_mm=std,
                optimization_scale_1000_per_mm=scale, scale_floor_used=bool(std < 1e-3),
                unnormalized_AC_design_rank=rank, unnormalized_AC_condition=condition,
                reference_z_min_mm=float(1000/x.max()), reference_z_max_mm=float(1000/x.min()),
                active_training_frames=len(rows), interpretation="curve conditioning only; does not remove curve/field/reference ambiguity")


def _increment_regularizer(increment, coefficient):
    smooth = (increment[:, :, 1:] - increment[:, :, :-1]).square().mean()
    smooth = smooth + (increment[:, :, :, 1:] - increment[:, :, :, :-1]).square().mean()
    return coefficient * (increment.square().mean() + smooth)


def solve_joint(data, train_indices, packet, train_corner_mask, initial_fit,
                geometry_weight=5., iterations=180, optimize_curve=True,
                photo_weight=1., lr=.035, curve_lr=.035, delta_limit_px=3.,
                regularization_weight=1e-4, trace_every=20, query_penalty_weight=.01,
                angular_basis=None, progress_callback=None, geometry_backend="frame_loop"):
    """Joint A/C+XYfield, fixed-curve controls, or matched geometry-only control.

    ``photo_weight=0`` is the matched geometry-only branch. Setting
    ``optimize_curve=False`` fixes the supplied initial A/C exactly; it also
    disables the joint gauge transform. Training masks are supplied by callers.
    No test frames enter querying, normalization, nuisance fitting, or best-state
    choice. Two endpoint iterations and affine photo nuisance match E37.
    Optional angular_basis[V,K], in data.uv order, confines the whole field to
    that angular span. It must include both UV columns so the C/field gauge
    remains prediction-preserving. None retains the original independent-view
    parameterization, step sizes, clamp and objective exactly.
    """
    if geometry_weight < 0 or photo_weight < 0 or geometry_weight + photo_weight <= 0:
        raise ValueError("Objective weights must be nonnegative and not both zero")
    if iterations < 0 or lr <= 0 or curve_lr <= 0 or delta_limit_px <= 0 \
            or regularization_weight < 0 or query_penalty_weight < 0 or trace_every <= 0:
        raise ValueError("Invalid solver configuration")
    aligned, initial_field = _align_packet_and_initial(data, packet, initial_fit)
    device = data["images"].device
    geometry, corner_coverage = _training_geometry(aligned, train_corner_mask, device)
    if geometry_backend == "frame_loop":
        gauge_geometry = geometry
        gauge_function = canonicalize_curve_field
        projected_mean_function = projected_training_field_mean
        geometry_objective = lambda field, a, c: torch.stack([
            geometry_loss(field, g, a, c) for g in geometry]).mean()
    elif geometry_backend == "batched":
        from scripts.calibration_validation.common.natural_texture_geometry_batch_e46 import (
            pack_geometry_frames, batched_canonicalize_curve_field,
            batched_projected_training_field_mean, batched_geometry_loss,
        )
        gauge_geometry = pack_geometry_frames(geometry)
        gauge_function = batched_canonicalize_curve_field
        projected_mean_function = batched_projected_training_field_mean
        geometry_objective = lambda field, a, c: batched_geometry_loss(field, gauge_geometry, a, c)
    else:
        raise ValueError("Unknown geometry backend; use frame_loop or batched")
    photo, photo_indices = _training_photo(data, train_indices) if photo_weight else (None, np.asarray(train_indices, dtype=np.int64))
    conditioning = _curve_conditioning(geometry, photo, geometry_weight, photo_weight)
    start = torch.as_tensor(initial_field, dtype=torch.float32, device=device)
    a0 = float(initial_fit["A"])
    c0 = float(initial_fit["C"])
    if not np.isfinite([a0, c0]).all():
        raise ValueError("Initial A/C must be finite")
    a0_tensor, c0_tensor = start.new_tensor(a0), start.new_tensor(c0)
    a0_tensor, c0_tensor, start, initial_gauge = gauge_function(
        start, a0_tensor, c0_tensor, gauge_geometry, optimize_curve)
    start = start.detach()
    basis = None
    coefficient_limit = delta_limit_px
    if angular_basis is None:
        delta = torch.zeros_like(start, requires_grad=True)
    else:
        phi = np.asarray(angular_basis, dtype=np.float64)
        if phi.ndim != 2 or phi.shape[0] != len(start) or not np.isfinite(phi).all():
            raise ValueError("angular_basis must be finite [V,K] in data.uv order")
        if np.linalg.matrix_rank(phi) != phi.shape[1]:
            raise ValueError("Angular columns must be independent on the observed views")
        uv_xy = np.asarray(data["uv"].detach().cpu(), dtype=float)
        uv_error = float(np.max(abs(phi @ np.linalg.lstsq(phi, uv_xy, rcond=None)[0]-uv_xy)))
        start_np = start.detach().cpu().numpy().reshape(len(start), -1)
        start_error = float(np.max(abs(phi @ np.linalg.lstsq(phi, start_np, rcond=None)[0]-start_np)))
        if uv_error > 1e-6 or start_error > 1e-5:
            raise ValueError("Angular basis must contain UV gauge and the entire initial field")
        basis = torch.as_tensor(phi, dtype=start.dtype, device=device)
        coefficient_limit = delta_limit_px / float(np.max(np.sum(abs(phi), axis=1)))
        delta = torch.zeros((phi.shape[1], *start.shape[1:]), dtype=start.dtype,
                            device=device, requires_grad=True)
    mu, scale = conditioning["invz_mean_1000_per_mm"], conditioning["optimization_scale_1000_per_mm"]
    slope = (a0_tensor/1000*scale).detach().requires_grad_(optimize_curve)
    pivot = (c0_tensor+a0_tensor/1000*mu).detach().requires_grad_(optimize_curve)
    parameters = [{"params": [delta], "lr": lr}]
    if optimize_curve:
        parameters.append({"params": [slope, pivot], "lr": curve_lr})
    optimizer = torch.optim.Adam(parameters)
    trace, best, best_loss, best_iteration = [], None, float("inf"), None
    best_raw_increment = None

    def current_state():
        if optimize_curve:
            a = slope/scale*1000
            c = pivot-slope/scale*mu
        else:
            a, c = a0_tensor, c0_tensor
        increment = delta if basis is None else torch.einsum("vk,kcij->vcij", basis, delta)
        a, c, field, gauge = gauge_function(start+increment, a, c, gauge_geometry, optimize_curve)
        return a, c, field, gauge

    for step in range(iterations+1):
        a, c, field, gauge = current_state()
        photo_loss = field.new_zeros(())
        query_penalty = field.new_zeros(())
        if photo_weight:
            sampled, query = sampled_images(photo, field, a, c)
            scores = photo_scores(sampled, photo["ref"], photo["valid"])
            photo_loss = _photo_frame_reduce(scores["charbonnier"].mean(-1), photo)
            h, w = photo["shape_hw"]
            outside = torch.relu(-query[..., 0]) + torch.relu(query[..., 0]-(w-1)) \
                + torch.relu(-query[..., 1]) + torch.relu(query[..., 1]-(h-1))
            per_frame_outside = (outside*photo["valid"][:, None]).sum(-1) \
                / photo["valid"].sum(-1)[:, None]
            query_penalty = _photo_frame_reduce(per_frame_outside.mean(-1), photo)
        geom_loss = geometry_objective(field, a, c) \
            if geometry_weight else field.new_zeros(())
        reg = _increment_regularizer(field-start, regularization_weight)
        loss = photo_weight*(photo_loss + query_penalty_weight*query_penalty) + geometry_weight*geom_loss + reg
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite joint objective at iteration {step}")
        value = float(loss.detach())
        if value < best_loss:
            best_loss, best_iteration = value, step
            best = (a.detach().clone(), c.detach().clone(), field.detach().clone())
            best_raw_increment = delta.detach().clone()
        if step % trace_every == 0 or step == iterations:
            row = dict(iteration=step, objective=value, photo=float(photo_loss.detach()),
                       geometry=float(geom_loss.detach()), regularization=float(reg.detach()),
                       outside_query_mean_l1_px=float(query_penalty.detach()),
                       A=float(a.detach()), C=float(c.detach()), gauge_shift=float(gauge.detach()),
                       canonical_field_increment_rms_px=float((field-start).detach().square().mean().sqrt()))
            if photo_weight:
                h, w = photo["shape_hw"]
                inside = (query[..., 0] >= 0) & (query[..., 0] <= w-1) \
                    & (query[..., 1] >= 0) & (query[..., 1] <= h-1)
                coverage = (inside & photo["valid"][:, None]).sum(-1)/photo["valid"].sum(-1)[:, None]
                row["min_training_query_coverage"] = float(coverage.detach().min())
                row["training_query_outside_count"] = int((~inside & photo["valid"][:, None]).sum().detach())
                row["min_affine_gain"] = float(scores["gain"].detach().min())
            trace.append(row)
            if progress_callback is not None:
                progress_callback(row)
        if step == iterations:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for group in optimizer.param_groups:
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in group["params"]):
                raise FloatingPointError(f"Nonfinite joint gradient at iteration {step}")
        optimizer.step()
        with torch.no_grad():
            delta.clamp_(-coefficient_limit, coefficient_limit)

    a, c, field = best
    # Fixed-curve output carries the exact Python values given by the caller,
    # rather than float32 roundtrip values. Joint results are actual fitted FP32.
    result_a = float(a.cpu()) if optimize_curve else a0
    result_c = float(c.cpu()) if optimize_curve else c0
    final_query_coverage = None
    if photo_weight:
        with torch.no_grad():
            _, final_query = sampled_images(photo, field, a, c)
            h, w = photo["shape_hw"]
            inside = (final_query[..., 0] >= 0) & (final_query[..., 0] <= w-1) \
                & (final_query[..., 1] >= 0) & (final_query[..., 1] <= h-1)
            final_query_coverage = dict(requested_view_pixel_pairs=int(photo["valid"].sum()*len(photo["uv"])),
                                        outside_count=int((~inside & photo["valid"][:, None]).sum()))
    return dict(A=result_a, C=result_c, b=0., field=field.cpu().numpy(),
                raw_A=float(initial_fit.get("raw_A", a0)), raw_C=float(initial_fit.get("raw_C", c0)),
                uv_vu=aligned["uv_vu"], image_shape_hw=np.asarray(aligned["image_shape_hw"], dtype=int),
                grid_hw=np.asarray(field.shape[-2:], dtype=int), field_mode="vector",
                frame_binding_status=aligned.get("frame_binding_status", "caller_supplied_source_frame_ids"),
                curve_fixed=not optimize_curve, training_objective=best_loss, best_iteration=best_iteration,
                trace=trace, curve_conditioning=conditioning, train_photo_indices=photo_indices.tolist(),
                train_corner_frame_indices=[g["frame_index"] for g in geometry],
                corner_coverage=corner_coverage,
                photo_group_keys=photo.get("group_keys", []) if photo_weight else [],
                final_training_query_coverage=final_query_coverage,
                initial_gauge_shift_px_per_step=float(initial_gauge.detach()),
                final_projected_training_field_mean_px_per_step=float(projected_mean_function(field, gauge_geometry).cpu()),
                max_raw_parameter_increment_px=float(best_raw_increment.abs().max().cpu()),
                max_canonical_field_increment_px=float((field-start).abs().max().cpu()),
                protocol=dict(curve="D=A/Z_mm+C, b=0; optimization uses centered/scaled training inverse depth",
                              reference="Frozen caller-supplied K/T and SL-derived LF-frame Z",
                              geometry="E37 along-D + transverse-native-pixel Charbonnier, frame means weighted equally",
                              geometry_backend=geometry_backend,
                              photo="E37 affine nuisance Charbonnier, within-source frames equal then source groups equal; without groups frames equal; fixed support",
                              sampling="native pixels, endpoint bilinear field, align_corners=True, two endpoint iterations",
                              gauge="joint: training-frame-equal mean projected field zero; fixed curve: no gauge transform",
                              regularization="canonical field increment magnitude/smoothness, gauge-invariant representative",
                              selection="minimum training objective from fixed iteration budget; no held-out selection",
                              iterations=iterations, geometry_weight=geometry_weight, photo_weight=photo_weight,
                              lr=lr, curve_lr=curve_lr, delta_limit_px=delta_limit_px,
                              delta_limit_definition="raw field increment before differentiable gauge; canonical field shift may differ",
                              outside_query_penalty="fixed valid support never dropped; native-pixel outside distance penalized and counts reported",
                              query_penalty_weight=query_penalty_weight,
                              regularization_weight=regularization_weight,
                              angular_basis=None if basis is None else basis.detach().cpu().tolist(),
                              angular_coefficients=0 if basis is None else int(basis.shape[1]),
                              raw_parameter_limit_px=float(coefficient_limit),
                              angular_scope="independent-view field" if basis is None else "whole initial field and increments in declared angular span; gauge contained"))


def _synthetic_inputs(depths=(700., 1000., 1450., 2000.), a=-2400., c=2.7):
    """Small planar scenes with independent known image translations."""
    h, w = 72, 96
    uvxy = np.array([[-1., 0.], [1., 0.], [0., -1.], [0., 1.]], dtype=np.float32)
    # Along means cancel in the training-frame gauge; transverse is nonzero.
    offsets = np.array([[-.15, .35], [-.15, -.2], [-.25, -.2], [.18, -.2]], dtype=np.float32)
    field = np.broadcast_to(offsets[:, :, None, None], (4, 2, 3, 4)).copy()
    yy, xx = np.mgrid[:h, :w].astype(np.float32)

    def scene(x, y):
        return .5 + .17*np.sin(.18*x+.06*y) + .13*np.cos(.15*y-.03*x) + .11*np.sin(.07*x-.12*y)

    yc, xc = np.mgrid[12:h-12:8, 12:w-12:8].astype(np.float32)
    xy = np.stack([xc.ravel(), yc.ravel()], -1)
    nc = len(xy)
    side, images, zs, refs = [], [], [], []
    for z in depths:
        displacement = (a/z+c)*uvxy+offsets
        side.append(xy[None]+displacement[:, None])
        images.append(np.stack([scene(xx-dx, yy-dy) for dx, dy in displacement]))
        zs.append(np.full(nc, z, dtype=np.float32))
        refs.append(scene(xy[:, 0], xy[:, 1]))
    n = len(depths)
    packet = dict(center_xy=np.tile(xy, (n, 1)), side_xy=np.concatenate(side, axis=1),
                  depth_mm=np.concatenate(zs), valid=np.ones((4, n*nc), dtype=bool),
                  corner_frame_index=np.repeat(np.arange(n), nc), frame_keys=np.array([str(i) for i in range(n)]),
                  image_shape_hw=np.array([h, w]), uv_vu=uvxy[:, ::-1],
                  frame_binding_status=np.array("synthetic_known_frames"))
    data = dict(images=torch.as_tensor(np.stack(images)), xy=torch.as_tensor(np.tile(xy[None], (n, 1, 1))),
                z=torch.as_tensor(np.stack(zs)), ref=torch.as_tensor(np.stack(refs)),
                valid=torch.ones((n, nc), dtype=torch.bool), uv=torch.as_tensor(uvxy), shape_hw=(h, w))
    true = dict(A=a, C=c, field=field, uv_vu=packet["uv_vu"], image_shape_hw=np.array([h, w]))
    return data, packet, true


def synthetic_checks(out=DEFAULT_OUT):
    """Known curve/shift, gauge/gradients, held-out isolation and depth support."""
    torch.set_num_threads(2)
    data, packet, true = _synthetic_inputs()
    mask = packet["corner_frame_index"] < 3
    geometry, _ = _training_geometry(packet, mask, "cpu")
    field = torch.as_tensor(true["field"])
    a, c = field.new_tensor(true["A"]), field.new_tensor(true["C"])
    ag, cg, fg, shift = canonicalize_curve_field(field, a, c, geometry, True)
    uv = data["uv"]
    before = (a/data["z"][0]+c)[None, :, None]*uv[:, None] + field_query(field, torch.as_tensor(packet["side_xy"])[None], data["shape_hw"])[0][:, :len(data["z"][0])]
    after = (ag/data["z"][0]+cg)[None, :, None]*uv[:, None] + field_query(fg, torch.as_tensor(packet["side_xy"])[None], data["shape_hw"])[0][:, :len(data["z"][0])]
    gauge_error = float((before-after).abs().max())
    arbitrary = .73
    _, c2, f2, _ = canonicalize_curve_field(field-arbitrary*uv[:, :, None, None], a, c+arbitrary, geometry, True)
    representative_error = max(float((fg-f2).abs().max()), float((cg-c2).abs()))
    if gauge_error > 2e-6 or representative_error > 2e-6:
        raise AssertionError("Gauge changed the physical displacement")

    fa, fc, ff, _ = canonicalize_curve_field(field, a, c, geometry, False)
    assert torch.equal(fa, a) and torch.equal(fc, c) and torch.equal(ff, field)
    perturbed = dict(true, A=-1800., C=2.2, field=np.zeros_like(true["field"]))
    fit = solve_joint(data, [0, 1, 2], packet, mask, perturbed, iterations=320, lr=.025, curve_lr=.025)
    geom_only = solve_joint(data, [0, 1, 2], packet, mask, perturbed,
                           iterations=320, photo_weight=0, lr=.025, curve_lr=.025)
    # Predictions, not arbitrary field/curve representatives, are the invariant.
    observed = packet["side_xy"]-packet["center_xy"][None]
    corrections = sample_field(fit["field"], packet["side_xy"], packet["image_shape_hw"])
    predictions = (fit["A"]/packet["depth_mm"]+fit["C"])[None, :, None]*uv.numpy()[:, None]+corrections
    prediction_max = float(np.max(abs(predictions-observed)))
    if prediction_max > .06 or abs((fit["A"]-true["A"])/true["A"]) > .02:
        raise AssertionError(dict(prediction_max_px=prediction_max, A=fit["A"], C=fit["C"]))

    altered = {k: v.clone() if torch.is_tensor(v) else v for k, v in data.items()}
    for key in ["images", "xy", "z", "ref"]:
        altered[key][3] = float("nan")
    altered_packet = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in packet.items()}
    altered_packet["side_xy"][:, ~mask] += 300
    altered_packet["depth_mm"][~mask] *= 4
    repeat = solve_joint(altered, [0, 1, 2], altered_packet, mask, perturbed,
                         iterations=320, lr=.025, curve_lr=.025)
    isolation_error = max(abs(fit["A"]-repeat["A"]), abs(fit["C"]-repeat["C"]),
                          float(np.max(abs(fit["field"]-repeat["field"]))))
    if isolation_error != 0:
        raise AssertionError("Held-out data affected a training parameter")

    fixed = solve_joint(data, [0, 1, 2], packet, mask, true,
                        iterations=30, optimize_curve=False)
    if fixed["A"] != true["A"] or fixed["C"] != true["C"]:
        raise AssertionError("Fixed-curve values changed")

    grad_a = torch.tensor(-1800., requires_grad=True)
    grad_c = torch.tensor(2.2, requires_grad=True)
    grad_field = torch.zeros_like(field, requires_grad=True)
    ga, gc, gf, _ = canonicalize_curve_field(grad_field, grad_a, grad_c, geometry, True)
    grad_loss = torch.stack([geometry_loss(gf, frame, ga, gc) for frame in geometry]).mean()
    grad_loss.backward()
    gradients = dict(A=float(grad_a.grad), C=float(grad_c.grad),
                     field_max=float(grad_field.grad.abs().max()))
    if not np.isfinite(list(gradients.values())).all() or any(abs(v) < 1e-8 for v in gradients.values()):
        raise AssertionError("Joint curve/field gradients are absent or nonfinite")

    shallow_data, shallow_packet, shallow_true = _synthetic_inputs((1499.9, 1500., 1500.1, 1500.2))
    shallow_geometry, _ = _training_geometry(shallow_packet, shallow_packet["corner_frame_index"] < 3, "cpu")
    shallow = _curve_conditioning(shallow_geometry, None, 5, 0)
    plane_data, plane_packet, _ = _synthetic_inputs((1500.,)*4)
    plane_geometry, _ = _training_geometry(plane_packet, plane_packet["corner_frame_index"] < 3, "cpu")
    plane = _curve_conditioning(plane_geometry, None, 5, 0)
    wide = geom_only["curve_conditioning"]
    if shallow["unnormalized_AC_condition"] < wide["unnormalized_AC_condition"]*100 \
            or plane["unnormalized_AC_design_rank"] != 1:
        raise AssertionError("Inverse-depth conditioning did not expose shallow/plane ambiguity")
    group_mean = _photo_frame_reduce(torch.tensor([1., 3., 10.]),
                                    {"group_ids": torch.tensor([0, 0, 1]), "group_keys": ["checker", "real"]})
    duplicated_group_mean = _photo_frame_reduce(torch.tensor([1., 3., 10., 10., 10.]),
                                               {"group_ids": torch.tensor([0, 0, 1, 1, 1]), "group_keys": ["checker", "real"]})
    assert float(group_mean) == 6. and torch.equal(group_mean, duplicated_group_mean)
    grouped = dict(data, photo_group_ids=np.array(["checker", "checker", "real", "unused_test"]))
    outside = solve_joint(grouped, [0, 1, 2], packet, mask, dict(true, C=50.),
                          geometry_weight=0., optimize_curve=False, iterations=0)
    if outside["final_training_query_coverage"]["outside_count"] <= 0 \
            or outside["trace"][0]["outside_query_mean_l1_px"] <= 0 \
            or outside["photo_group_keys"] != ["checker", "real"]:
        raise AssertionError("Fixed-support outside/group audit did not execute")
    result = dict(status="passed", synthetic_not_real_precision=True,
                  gauge_prediction_max_difference_px=gauge_error,
                  gauge_representative_max_difference=representative_error,
                  gauge_projected_mean_after=float(projected_training_field_mean(fg, geometry)),
                  joint_true_A=true["A"], joint_recovered_A=fit["A"], joint_recovered_C=fit["C"],
                  joint_all_frame_max_forward_error_px=prediction_max,
                  joint_training_objective=fit["training_objective"],
                  geometry_only_A=geom_only["A"], geometry_only_C=geom_only["C"],
                  test_mutation_parameter_max_difference=isolation_error,
                  fixed_curve_A_C_unchanged=True, curve_field_gradients=gradients,
                  source_group_balanced_mean=float(group_mean),
                  repeated_real_group_balanced_mean=float(duplicated_group_mean),
                  outside_query_fixed_support=outside["final_training_query_coverage"],
                  outside_query_native_l1_penalty=outside["trace"][0]["outside_query_mean_l1_px"],
                  training_source_group_keys=outside["photo_group_keys"],
                  wide_depth_conditioning=wide, shallow_depth_conditioning=shallow,
                  single_plane_conditioning=plane)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out/"synthetic_checks.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for name, current in [("joint", fit), ("geometry_only", geom_only), ("fixed_curve", fixed)]:
        np.savez_compressed(out/("synthetic_"+name+".npz"), A=current["A"], C=current["C"], field=current["field"])
        (out/("synthetic_"+name+"_trace.json")).write_text(json.dumps(current["trace"], indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if not args.self_test:
        parser.error("This is a reusable solver; invoke --self-test or import solve_joint")
    print(json.dumps(synthetic_checks(args.out), indent=2))
