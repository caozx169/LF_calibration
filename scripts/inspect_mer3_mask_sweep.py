"""Compare a moving-card RAW sequence without inventing fixed mask groups.

Uses the brightest sequence frame as a relative DN reference, then separates
local brightness changes from changes within the provisional microlens cells.
The result is an angular-selectivity diagnostic, not optical transmittance or
a certification of all 49 calibrated rays.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def inspect_region(raw, reference, centers, fy, fx, side=40):
    row, col = round(fy * (centers.shape[0] - 1)), round(fx * (centers.shape[1] - 1))
    points = np.rint(centers[row - side // 2:row + side // 2,
                              col - side // 2:col + side // 2]).astype(np.int32)
    dv, du = np.mgrid[-3:4, -3:4]
    sy, sx = points[..., 0, None, None] + dv, points[..., 1, None, None] + du
    denominator = reference[sy, sx].astype(np.float64)
    valid = (denominator > 20) & (denominator < 250)
    values = raw[sy, sx].astype(np.float64)
    ratio = np.divide(values, denominator, out=np.zeros_like(values), where=valid)
    counts = valid.sum(axis=(-1, -2))
    level = np.divide(ratio.sum(axis=(-1, -2)), counts,
                      out=np.zeros(points.shape[:2]), where=counts > 0)
    usable = (level > .05) & (counts >= 45)
    record = {
        "field_fraction_yx": [fy, fx],
        "native_center_yx": centers[row, col].tolist(),
        "grid_side_lenslets": side,
        "usable_lenslets": int(usable.sum()),
        "mean_saved_dn_ratio": float(level.mean()),
    }
    if usable.sum() < 100:
        record["status"] = "TOO_DARK_FOR_ANGULAR_SHAPE"
        return record
    normalized = ratio / np.maximum(level[..., None, None], 1e-9)
    ratio_maps, shape_maps = [], []
    for py in range(2):
        for px in range(2):
            mask = valid & usable[..., None, None] & (sy % 2 == py) & (sx % 2 == px)
            count = mask.sum(axis=(0, 1))
            if not np.all(count > 0):
                raise RuntimeError("Missing CFA support in a usable region")
            ratio_maps.append(np.where(mask, ratio, 0).sum(axis=(0, 1)) / count)
            shape_maps.append(np.where(mask, normalized, 0).sum(axis=(0, 1)) / count)
    response = np.mean(ratio_maps, axis=0)
    shape = np.mean(shape_maps, axis=0)
    lr_ratio = float(response[:, -2:].mean() - response[:, :2].mean())
    tb_ratio = float(response[-2:, :].mean() - response[:2, :].mean())
    lr_shape = float(shape[:, -2:].mean() - shape[:, :2].mean())
    tb_shape = float(shape[-2:, :].mean() - shape[:2, :].mean())
    # A first-order spatial-only estimate: edge columns' centres are 5 native
    # pixels apart, versus approximately 7 native pixels per spatial lenslet.
    grad_y, grad_x = np.gradient(level)
    field_lr = float(np.median(grad_x[usable]) * 5 / 7 / level[usable].mean())
    field_tb = float(np.median(grad_y[usable]) * 5 / 7 / level[usable].mean())
    record.update({
        "status": "USABLE_RELATIVE_SHAPE",
        "saved_dn_ratio_7x7": response.tolist(),
        "normalized_shape_7x7": shape.tolist(),
        "ratio_right_minus_left": lr_ratio,
        "ratio_bottom_minus_top": tb_ratio,
        "shape_right_minus_left": lr_shape,
        "shape_bottom_minus_top": tb_shape,
        "spatial_only_shape_lr_first_order_estimate": field_lr,
        "spatial_only_shape_tb_first_order_estimate": field_tb,
        "per_cfa_shape_right_minus_left": [float(s[:, -2:].mean() - s[:, :2].mean()) for s in shape_maps],
    })
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--centers", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    files = sorted(args.raw_dir.glob("*.raw"))
    if not files:
        raise ValueError("No RAW sequence")
    frames = []
    for path in files:
        if path.stat().st_size != 4504 * 4504:
            raise ValueError(f"Incomplete RAW: {path}")
        frames.append(np.fromfile(path, np.uint8).reshape(4504, 4504))
    centers = np.load(args.centers)
    ref_index = int(np.argmax([raw.mean() for raw in frames]))
    reference = frames[ref_index]
    records = []
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 16)
    columns, tile_width, tile_height = 4, 350, 610
    sheet = Image.new("RGB", (columns * tile_width, int(np.ceil(len(frames) / columns)) * tile_height), "#151b23")
    draw = ImageDraw.Draw(sheet)
    macro_sheet = Image.new("RGB", (columns * 260, int(np.ceil(len(frames) / columns)) * 270), "#151b23")
    macro_draw = ImageDraw.Draw(macro_sheet)
    for i, (path, raw) in enumerate(zip(files, frames)):
        regions = [inspect_region(raw, reference, centers, fy, fx)
                   for fy in [.15, .5, .85] for fx in [.15, .5, .85]]
        right_middle = inspect_region(raw, reference, centers, .5, .7)
        left_middle = inspect_region(raw, reference, centers, .5, .3)
        record = {
            "index": i + 1, "filename": path.name, "bytes": path.stat().st_size,
            "physical_mask_label": None,
            "raw_mean_dn": float(raw.mean()),
            "raw_percentiles_p0_p50_p90_p99_p999_max": np.percentile(raw, [0, 50, 90, 99, 99.9, 100]).tolist(),
            "saturation_fraction": float(np.mean(raw == 255)),
            "zero_fraction": float(np.mean(raw == 0)),
            "regions9": regions, "right_middle": right_middle, "left_middle": left_middle,
        }
        records.append(record)
        x, y = (i % columns) * tile_width, (i // columns) * tile_height
        gray = np.rint(np.clip(raw / 200, 0, 1) * 255).astype(np.uint8)
        macro = cv2.resize(gray, (320, 320), interpolation=cv2.INTER_AREA)
        # Mark the same right-middle ROI used in the main comparison.
        cy, cx = right_middle["native_center_yx"]
        radius = 40 * 7 / 2
        xy0 = tuple(np.rint([(cx - radius) / 4504 * 320, (cy - radius) / 4504 * 320]).astype(int))
        xy1 = tuple(np.rint([(cx + radius) / 4504 * 320, (cy + radius) / 4504 * 320]).astype(int))
        cv2.rectangle(macro, xy0, xy1, 255, 1)
        sheet.paste(Image.fromarray(macro).convert("RGB"), (x + 15, y + 40))
        mx, my = (i % columns) * 260, (i // columns) * 270
        macro_sheet.paste(Image.fromarray(macro).resize((240, 240), Image.Resampling.LANCZOS).convert("RGB"), (mx + 10, my + 25))
        macro_draw.text((mx + 10, my + 4), f"{i + 1:02d} | {path.name[12:21]}", font=font, fill="white")
        patch = gray[2224:2280, 2224:2280]
        sheet.paste(Image.fromarray(patch).resize((224, 224), Image.Resampling.NEAREST).convert("RGB"), (x + 63, y + 375))
        draw.text((x + 15, y + 3), f"{i + 1:02d} | {path.name[12:21]} | display 0-200 DN", font=font, fill="white")
        draw.text((x + 15, y + 22), f"mean {raw.mean():.1f} DN | boxed ROI fixed", font=font, fill="#c8d3df")
        print(json.dumps({"index": i + 1, "central_ratio": regions[4]["mean_saved_dn_ratio"],
                          "central_status": regions[4]["status"],
                          "right_middle_lr": right_middle.get("shape_right_minus_left")}), flush=True)
    sheet.save(args.output / "mask_sweep_contact.png")
    macro_sheet.save(args.output / "card_motion_overview.png")

    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
    comparison = [records[3], records[6]] if len(records) >= 7 else []
    if comparison and all(row["right_middle"]["status"] == "USABLE_RELATIVE_SHAPE" for row in comparison):
        fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), constrained_layout=True)
        colours = ["#2563eb", "#dc2626"]
        for j, (row, colour) in enumerate(zip(comparison, colours)):
            region = row["right_middle"]
            shape = np.array(region["normalized_shape_7x7"])
            ax = axes[0, j]
            im = ax.imshow(shape, cmap="coolwarm", vmin=.8, vmax=1.2, interpolation="nearest",
                           extent=(-3.5, 3.5, 3.5, -3.5))
            ax.set_xticks(range(-3, 4)); ax.set_yticks(range(-3, 4))
            ax.set_xlabel("同一微像内横向偏移 / sensor px")
            ax.set_ylabel("纵向偏移 / sensor px")
            ax.set_title(f"第{row['index']:02d}张：左右端差 {100 * region['shape_right_minus_left']:+.1f}%")
            fig.colorbar(im, ax=ax, fraction=.046, label="已除局部平均变暗的响应")
            axes[1, 0].plot(range(-3, 4), shape.mean(axis=0), "o-", color=colour, label=f"第{row['index']:02d}张")
        axes[1, 0].axhline(1, color="gray", linewidth=.8)
        axes[1, 0].set(xlabel="微像内横向偏移 / sensor px", ylabel="归一化响应",
                       title="同一区域的横向响应方向发生反转")
        axes[1, 0].legend()
        positions = np.arange(len(comparison))
        axes[1, 1].bar(positions - .16, [100 * row["right_middle"]["shape_right_minus_left"] for row in comparison],
                       width=.32, label="观测的微像左右端差")
        axes[1, 1].bar(positions + .16, [100 * row["right_middle"]["spatial_only_shape_lr_first_order_estimate"] for row in comparison],
                       width=.32, label="普通视场梯度的一阶估计")
        axes[1, 1].set_xticks(positions, [f"第{row['index']:02d}张" for row in comparison])
        axes[1, 1].set(ylabel="相对响应差 / %", title="微像变化大于局部视场梯度")
        axes[1, 1].axhline(0, color="gray", linewidth=.8)
        axes[1, 1].legend(fontsize=8)
        for ax in axes[1]:
            ax.grid(axis="y", alpha=.2)
        fig.suptitle(f"固定右中区域：40×40颗微透镜，四种CFA相位分别统计\n第{ref_index + 1:02d}张仅作相对参考；不补色、不平场；百分比为保存DN响应，不是光学透过率", fontsize=12)
        fig.savefig(args.output / "horizontal_selectivity_same_region.png", dpi=145)
        plt.close(fig)

    result = {
        "status": "RELATIVE_MASK_SWEEP_DIAGNOSTIC_VERTICAL_UNTESTED",
        "source_host": "P16Gen2", "source_remote_directory": "D:\\20261012",
        "local_source_directory": str(args.raw_dir.resolve()),
        "source_bytes": sum(row["bytes"] for row in records),
        "user_declared": {"sequence": "card moved from left to right; exact mask positions not labelled",
                          "exposure_and_gain_changed": False},
        "reference_frame_index": ref_index + 1,
        "reference_meaning": "Brightest sequence frame, not independently certified fully unmasked.",
        "processing": "Same-native-pixel saved-DN ratios; per-lenslet mean removed for shape controls; four CFA phases pooled equally. No demosaicing, flat field, inverse gamma or native RAW interpolation.",
        "regions": "9 grid regions plus fixed middle-left x=0.3 and middle-right x=0.7; each 40x40 lenslets.",
        "signal_exclusion": "Cells whose mean ratio is <=0.05 or whose valid reference pixels are fewer than45/49 are excluded; fewer than100 cells yields no angular shape.",
        "frames": records,
        "limitations": [
            "Left-to-right sweep is not labelled complementary half-pupil states; no such groups were invented.",
            "Exposure and gain are user-declared; no embedded acquisition settings or radiometric linearity proof.",
            "Percentages measure saved-DN response shape, not physical transmittance, extinction or crosstalk.",
            "The spatial-gradient control is first-order, not a complete optical model.",
            "Horizontal direction dependence does not certify vertical separation, all49 ray mappings, exact gap or tilt.",
        ],
    }
    (args.output / "mask_sweep_inspection.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": result["status"], "reference_frame": ref_index + 1, "frames": len(records),
                      "source_bytes": result["source_bytes"]}))


if __name__ == "__main__":
    main()
