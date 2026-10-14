"""Opt-in batching of E38/E46's existing frame-balanced corner objective.

Only the execution shape changes: pad the original training-frame geometries,
query their common field once, and reduce valid pairs within each frame before
the equal frame mean. No images, calibration or solver state are changed.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT

import argparse
import csv
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as F

from scripts.calibration_validation.common.texture_sl_experiment import field_query, geometry_loss
from scripts.calibration_validation.common.natural_texture_joint import (
    _training_geometry, _synthetic_inputs, projected_training_field_mean,
    canonicalize_curve_field,
)


REPO = Path(__file__).resolve().parents[3]
DEFAULT_OUT = RUNS_ROOT / 'calibration/20261011_texture_angular_e46/texture/geometry_backend_probe'


def pack_geometry_frames(geometry_frames):
    """Pack an unchanged `_training_geometry` list; pads are never scored.

    Call once before optimization. Source frames may have different lengths
    and different valid-view masks. Empty frames are already omitted by the
    original producer, and are rejected here rather than silently reweighted.
    """
    if not geometry_frames:
        raise ValueError("At least one nonempty original training frame is required")
    first = geometry_frames[0]
    shape_hw = tuple(int(x) for x in first["shape_hw"])
    uv = first["uv"]
    lengths = [int(g["z"].numel()) for g in geometry_frames]
    maximum = max(lengths)
    sides, deltas, depths, masks = [], [], [], []
    for g, length in zip(geometry_frames, lengths):
        if tuple(int(x) for x in g["shape_hw"]) != shape_hw or not torch.equal(g["uv"], uv):
            raise ValueError("A batch must share the exact original image domain and UV order")
        for key in ("side", "delta", "z"):
            if g[key].dtype != torch.float32 or g[key].device != uv.device:
                raise ValueError("Keep the original FP32/device; this backend does not cast inputs")
        if g["valid"].dtype != torch.bool or not bool(g["valid"].any()):
            raise ValueError("The original geometry frame must have at least one valid pair")
        if g["side"].shape != (len(uv), length, 2) or g["delta"].shape != g["side"].shape \
                or g["valid"].shape != (len(uv), length):
            raise ValueError("Original geometry shapes do not match [view, point, XY]")
        pad = maximum - length
        sides.append(F.pad(g["side"], (0, 0, 0, pad)))
        deltas.append(F.pad(g["delta"], (0, 0, 0, pad)))
        depths.append(F.pad(g["z"], (0, pad), value=1.0))
        masks.append(F.pad(g["valid"], (0, pad), value=False))
    valid = torch.stack(masks)
    return dict(side=torch.stack(sides), delta=torch.stack(deltas), z=torch.stack(depths),
                valid=valid, valid_count=valid.sum((1, 2)).to(dtype=torch.float32),
                uv=uv, shape_hw=shape_hw, lengths=tuple(lengths),
                frame_indices=tuple(g.get("frame_index", i) for i, g in enumerate(geometry_frames)))


def _frame_means(values, batch):
    # Mask before reduction, not a pooled valid-pair average across all frames.
    return torch.where(batch["valid"], values, 0.0).sum((1, 2)) / batch["valid_count"]


def batched_projected_training_field_mean(field, batch):
    """Same differentiable C/field gauge, one field query for all frames."""
    offset = field_query(field, batch["side"], batch["shape_hw"])
    uv = batch["uv"]
    along = (offset * uv[None, :, None]).sum(-1) / uv.square().sum(-1)[None, :, None]
    return _frame_means(along, batch).mean()


def batched_geometry_loss(field, batch, a, c):
    """Same along/transverse Charbonnier and equal original frame weights."""
    offset = field_query(field, batch["side"], batch["shape_hw"])
    uv = batch["uv"]
    residual = batch["delta"] - offset - (a / batch["z"] + c)[:, None, :, None] * uv[None, :, None]
    l2 = uv.square().sum(-1)
    along = (residual * uv[None, :, None]).sum(-1) / l2[None, :, None]
    unit_perp = torch.stack([-uv[:, 1], uv[:, 0]], -1) / l2.sqrt()[:, None]
    transverse = (residual * unit_perp[None, :, None]).sum(-1)
    along_loss = torch.sqrt(along.square() + 1e-6) - .001
    transverse_loss = torch.sqrt(transverse.square() + 1e-6) - .001
    return (_frame_means(along_loss, batch) + _frame_means(transverse_loss, batch)).mean()


def batched_canonicalize_curve_field(field, a, c, batch, optimize_curve=True):
    """Optional drop-in gauge companion; fixed-curve behavior stays unchanged."""
    if not optimize_curve:
        return a, c, field, field.new_zeros(())
    g = batched_projected_training_field_mean(field, batch)
    return a, c + g, field - g * batch["uv"][:, :, None, None], g


def _objective(kind, backend, field, a, c, frames, batch):
    if kind == "gauge":
        return (projected_training_field_mean(field, frames) if backend == "original" else
                batched_projected_training_field_mean(field, batch))
    if kind == "canonical_geometry":
        a, c, field, _ = (canonicalize_curve_field(field, a, c, frames) if backend == "original" else
                          batched_canonicalize_curve_field(field, a, c, batch))
    if backend == "original":
        return torch.stack([geometry_loss(field, g, a, c) for g in frames]).mean()
    return batched_geometry_loss(field, batch, a, c)


def _numerics(fixture_name, frames, batch, initial, device):
    shape = initial["field"].shape
    pattern = np.sin(np.arange(np.prod(shape), dtype=np.float32).reshape(shape) * .37)
    # Fixed perturbations, selected independently of all held-out measurements.
    cases = [("base", 0., 0., 0.), ("small", .05, .007, .04), ("moderate", .2, -.011, -.07)]
    rows = []
    for case, amplitude, a_fraction, c_delta in cases:
        values = torch.as_tensor(initial["field"] + amplitude * pattern, dtype=torch.float32, device=device)
        avalue = float(initial["A"] * (1. + a_fraction))
        cvalue = float(initial["C"] + c_delta)
        for kind in ("gauge", "geometry", "canonical_geometry"):
            results = {}
            for backend in ("original", "batched"):
                field = values.detach().clone().requires_grad_()
                a = field.new_tensor(avalue, requires_grad=True)
                c = field.new_tensor(cvalue, requires_grad=True)
                loss = _objective(kind, backend, field, a, c, frames, batch)
                grads = torch.autograd.grad(loss, (field, a, c), allow_unused=True)
                results[backend] = (float(loss.detach().cpu()),
                                    [g.detach().cpu() if g is not None else None for g in grads])
            old, new = results["original"], results["batched"]
            row = dict(fixture=fixture_name, device=device, case=case, objective=kind,
                       original_value=old[0], batched_value=new[0], value_abs_diff=abs(old[0]-new[0]))
            torch.testing.assert_close(torch.tensor(old[0]), torch.tensor(new[0]), atol=2e-6, rtol=3e-5)
            for name, g0, g1 in zip(("field", "A", "C"), old[1], new[1]):
                if g0 is None or g1 is None:
                    if g0 is not None or g1 is not None:
                        raise AssertionError("Gradient participation changed")
                    row[name + "_gradient_unused"] = True
                    continue
                torch.testing.assert_close(g0, g1, atol=2e-6, rtol=3e-5)
                diff = g1.double()-g0.double()
                row[name + "_gradient_max_abs_diff"] = float(diff.abs().max())
                row[name + "_gradient_rel_l2_diff"] = float(diff.norm() / g0.double().norm().clamp_min(1e-20))
            rows.append(row)
    return rows


def _timing(fixture_name, frames, batch, initial, device, repeats, trials):
    field = torch.as_tensor(initial["field"], dtype=torch.float32, device=device).clone().requires_grad_()
    a = field.new_tensor(initial["A"], requires_grad=True)
    c = field.new_tensor(initial["C"], requires_grad=True)

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    def step(backend):
        field.grad = a.grad = c.grad = None
        _objective("canonical_geometry", backend, field, a, c, frames, batch).backward()

    for backend in ("original", "batched"):
        for _ in range(2):
            step(backend)
    sync()
    rows = []
    # Alternate order to limit drift from the concurrently running parent job.
    for trial in range(trials):
        order = ("original", "batched") if trial % 2 == 0 else ("batched", "original")
        for backend in order:
            sync()
            start = time.perf_counter()
            for _ in range(repeats):
                step(backend)
            sync()
            rows.append(dict(fixture=fixture_name, device=device, trial=trial, backend=backend,
                             repeats=repeats, forward_backward_ms=(time.perf_counter()-start)*1000/repeats))
    medians = {backend: statistics.median(r["forward_backward_ms"] for r in rows if r["backend"] == backend)
               for backend in ("original", "batched")}
    return rows, dict(fixture=fixture_name, device=device, **{k+"_ms": v for k, v in medians.items()},
                      median_speedup=medians["original"]/medians["batched"])


def _fixtures():
    # Existing synthetic producer is reused verbatim; its tiny images stay CPU.
    data, synthetic, truth = _synthetic_inputs()
    del data
    mask = np.ones(len(synthetic["depth_mm"]), dtype=bool)
    fixtures = [("synthetic_original", synthetic, mask, truth)]
    ragged = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in synthetic.items()}
    p = np.arange(len(mask))
    for v in range(len(ragged["valid"])):
        ragged["valid"][v, (p + 2*v) % 7 == 0] = False
    ragged_mask = (p % 5) != (ragged["corner_frame_index"] % 5)
    fixtures.append(("synthetic_ragged_partial_masks", ragged, ragged_mask, truth))

    # Reuse the live E46 roster/eligibility functions, without prepare_data or images.
    from scripts.calibration_validation.common.texture_angular_e46 import source_data, eligible
    from scripts.calibration_validation.common.texture_sl_corner_bridge import fit_global_curve
    packet, _, keys, key_fold, _ = source_data("20260526_2")
    ids = packet["corner_frame_index"]
    actual_mask = np.array([key_fold[keys[int(i)]] != 0 for i in ids]) & eligible(packet)
    initial = fit_global_curve(packet, actual_mask)
    initial["field"] = np.zeros((len(packet["uv_vu"]), 2, 3, 4), dtype=np.float32)
    fixtures.append(("20260526_2_actual_fold0", packet, actual_mask, initial))
    return fixtures


def _write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--devices", nargs="+", choices=("cpu", "cuda"), default=["cpu"],
                        help="CUDA probe is explicit opt-in; avoid competing with an active GPU solver")
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    fixtures = _fixtures()
    numerical_rows, timing_rows, timing_summary, coverage = [], [], [], []
    devices = [d for d in args.devices if d == "cpu" or torch.cuda.is_available()]
    for fixture_name, packet, train, initial in fixtures:
        for device in devices:
            frames, records = _training_geometry(packet, train, device)
            batch = pack_geometry_frames(frames)
            payload = sum(v.numel()*v.element_size() for v in batch.values() if torch.is_tensor(v))
            coverage.append(dict(fixture=fixture_name, device=device, frames=len(frames),
                                 source_frame_indices=list(batch["frame_indices"]),
                                 source_points_per_frame=list(batch["lengths"]),
                                 valid_pairs_per_frame=batch["valid_count"].cpu().tolist(),
                                 packed_shape=list(batch["side"].shape), packed_tensor_bytes=payload,
                                 original_training_coverage=records, A=initial["A"], C=initial["C"]))
            numerical_rows.extend(_numerics(fixture_name, frames, batch, initial, device))
            print("NUMERICS PASS", fixture_name, device, len(frames), "frames", payload, "bytes", flush=True)
            if fixture_name != "synthetic_ragged_partial_masks":
                rows, summary = _timing(fixture_name, frames, batch, initial, device, args.repeats, args.trials)
                timing_rows.extend(rows)
                timing_summary.append(summary)
                print("TIMING", json.dumps(summary), flush=True)
    _write_csv(args.out/"numerical_comparison.csv", numerical_rows)
    _write_csv(args.out/"timing.csv", timing_rows)
    summary = dict(
        status="FP32 values and field/A/C gradients agree within explicit numerical tolerances",
        source_packet=str(RUNS_ROOT / 'calibration/20261009_natural_texture_e38/inputs/20260526_2/corner_packet.npz'),
        source_functions=["natural_texture_joint._training_geometry", "texture_angular_e46.source_data",
                          "texture_angular_e46.eligible", "texture_sl_experiment.field_query/geometry_loss"],
        devices=devices, dtype="torch.float32", value_atol=2e-6, gradient_atol=2e-6, rtol=3e-5,
        numerical_comparisons=len(numerical_rows), coverage=coverage, timing=timing_summary,
        packing="Safe finite padding; pad valid=False; per-frame valid-pair mean then equal frame mean",
        initial_field="Synthetic known field; real zeros with train-only existing fit_global_curve A/C, fixed perturbations",
        source_roster_note="32 source checker keys and index%5 fold0 imply 25 training frames, not 26; exact E46 split retained",
        calls_per_canonical_geometry="Original 2*training-frame count field queries; batched 2 field queries",
        gpu_timing_limit="Concurrent parent CUDA research job; synchronized wall times, not an isolated end-to-end solver benchmark",
        change_boundary="Only new opt-in module and probe artifacts; running solver/runner/objective/images unchanged",
        trajectory_limit="Mathematically same objective; FP32 reduction and CUDA accumulation order can differ; not bit-identical trajectory certification",
        torch_version=torch.__version__, cpu_threads=torch.get_num_threads(),
    )
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = ["# E46 同目标批量几何后端候选", "",
             "现运行 solver 未改动。新模块只将既有训练帧 padding 后一次查询场，保持原 mask、FP32、每帧先均值再等权帧平均、Cgauge 与 along/transverse Charbonnier。", "",
             "真实来源为 E38 的 20260526_2 packet，经当前 E46 source_data/eligible/index%5 分折。32帧的 fold0 实际训练25帧；未按预期26帧改名册。", "",
             "原始合成、不等点数/部分视角mask合成、真实fold0三种输入，零/小/中 field及A/C扰动，分别比较 gauge、geometry、canonical geometry 的值及 field/A/C 梯度。", "",
             "|输入|设备|原逐帧(ms)|批量(ms)|倍速|", "|---|---|---:|---:|---:|"]
    for row in timing_summary:
        lines.append(f"|{row['fixture']}|{row['device']}|{row['original_ms']:.3f}|{row['batched_ms']:.3f}|{row['median_speedup']:.2f}|")
    lines += ["", "计时包括 canonical gauge 与 geometry 的前向/反向，不包括图像/优化器/完整 solver。GPU 上父进程同时运行，墙钟比值只代表这一有界比较。", "",
              "数值容差：atol=2e-6、rtol=3e-5；逐项差异见 numerical_comparison.csv。批量化改变FP32归约/CUDA累加次序，不承诺逐位相同优化轨迹。父代理决定是否将其 opt-in 接入，本文没有替换正在运行的任何代码。"]
    (args.out/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
