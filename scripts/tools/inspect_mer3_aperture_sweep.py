"""Inspect a manually captured aperture sweep without assigning unknown f-stops.

Keeps RAW untouched. Four CFA parity means are pooled equally for local
response templates; native samples are not demosaiced or flat-corrected.
Reported half-modulation widths describe these response templates, not an
independently calibrated optical PSF or MLA-sensor distance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def half_width(profile, threshold):
    peak = int(np.argmax(profile))
    left = right = None
    for i in range(peak - 1, -1, -1):
        if profile[i] < threshold:
            left = i + (threshold - profile[i]) / (profile[i + 1] - profile[i])
            break
    for i in range(peak + 1, len(profile)):
        if profile[i] < threshold:
            right = i - 1 + (profile[i - 1] - threshold) / (profile[i - 1] - profile[i])
            break
    return None if left is None or right is None else float(right - left)


def local_template(raw, centers, fy, fx):
    """7x7 mean brightness around integer-rounded centres of 12x12 lenslets at a field position.

    Reading limit: this is a zeroth moment (how much light lands where). It cannot tell whether that light
    carries angular information or what share of the total it is; see AGENTS.md "观测量能说明什么".
    Integer rounding also means the template is sampled at this patch's fixed sub-pixel lattice phase.
    """
    rows, cols = centers.shape[:2]
    row, col = round(fy * (rows - 1)), round(fx * (cols - 1))
    points = np.rint(centers[row - 6:row + 6, col - 6:col + 6]).astype(np.int32)
    values = []
    for dv in range(-3, 4):
        for du in range(-3, 4):
            sy, sx = points[..., 0] + dv, points[..., 1] + du
            measured = raw[sy, sx].astype(np.float64)
            parity_means = []
            for py in range(2):
                for px in range(2):
                    selected = measured[(sy % 2 == py) & (sx % 2 == px)]
                    if not selected.size:
                        raise RuntimeError("Local template does not support all CFA phases")
                    parity_means.append(float(selected.mean()))
            values.append(float(np.mean(parity_means)))
    template = np.array(values).reshape(7, 7)
    py, px = np.unravel_index(template.argmax(), template.shape)
    centered = np.roll(template, (3 - py, 3 - px), axis=(0, 1))
    low, peak = float(centered.min()), float(centered.max())
    threshold = (low + peak) / 2
    modulation = (peak - low) / max(peak + low, 1e-9)
    y, x = np.rint(centers[row, col]).astype(int)
    patch = raw[y - 28:y + 28, x - 28:x + 28]
    return {
        "field_fraction_yx": [fy, fx], "native_center_yx": [int(y), int(x)],
        "lenslets_averaged": points.shape[0] * points.shape[1],
        "cfa_pooling": "Equal mean of actual R/G1/G2/B samples at each offset; no colour gain or interpolation.",
        "template_dn": template.tolist(), "peak_centered_template_dn": centered.tolist(),
        "minimum_dn": low, "peak_dn": peak, "modulation": modulation,
        "half_modulation_width_x_sensor_px": half_width(centered[3], threshold),
        "half_modulation_width_y_sensor_px": half_width(centered[:, 3], threshold),
        "half_modulation_core_area_sensor_px2": int(np.count_nonzero(centered >= threshold)),
        "original_template_peak_offset_dv_du": [int(py - 3), int(px - 3)],
    }, patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--centers", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    centers = np.load(args.centers)
    files = sorted(args.raw_dir.glob("*.raw"))
    if not files:
        raise ValueError("No RAW files")
    rows, all_patches = [], []
    for index, path in enumerate(files, 1):
        if path.stat().st_size != 4504 * 4504:
            raise ValueError(f"Unexpected RAW byte count: {path}")
        raw = np.fromfile(path, np.uint8).reshape(4504, 4504)
        green = np.concatenate([raw[0::2, 1::2].ravel(), raw[1::2, 0::2].ravel()])
        histogram = np.bincount(green, minlength=256)
        levels = np.argsort(histogram)[-10:][::-1]
        zones, patches = [], []
        for fy in [.15, .5, .85]:
            for fx in [.15, .5, .85]:
                zone, patch = local_template(raw, centers, fy, fx)
                zones.append(zone); patches.append(patch)
        row = {
            "index": index, "filename": path.name, "bytes": path.stat().st_size,
            "f_number": None, "raw_shape_h_w": list(raw.shape),
            "raw_percentiles_p0_p50_p90_p99_p999_max": np.percentile(raw, [0, 50, 90, 99, 99.9, 100]).tolist(),
            "raw_mean_dn": float(raw.mean()), "saturation_fraction": float(np.mean(raw == 255)),
            "zero_fraction": float(np.mean(raw == 0)),
            "cfa_parity_medians_dn": [float(np.median(raw[dy::2, dx::2])) for dy in range(2) for dx in range(2)],
            "green_top10_dn_counts": [[int(level), int(histogram[level])] for level in levels],
            "green_top10_fraction": float(histogram[levels].sum() / green.size),
            "green_modal_dn": int(levels[0]), "green_modal_fraction": float(histogram[levels[0]] / green.size),
            "zones": zones,
        }
        rows.append(row); all_patches.append(patches)
        print(json.dumps({"index": index, "saturation_fraction": row["saturation_fraction"],
                          "central_width_x_y": [zones[4]["half_modulation_width_x_sensor_px"], zones[4]["half_modulation_width_y_sensor_px"]],
                          "central_modulation": zones[4]["modulation"]}), flush=True)

    # One scalar display scale per frame, shared by all CFA phases. No gamma.
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 15)
    tile, label = 256, 40
    sheet = Image.new("RGB", (len(rows) * tile, 3 * (tile + label)), "#151b23")
    draw = ImageDraw.Draw(sheet)
    for column, (row, patches) in enumerate(zip(rows, all_patches)):
        high = row["raw_percentiles_p0_p50_p90_p99_p999_max"][4]
        for band, zone_index in enumerate([0, 4, 8]):
            patch = patches[zone_index]
            gray = np.rint(np.clip(patch / max(high, 1), 0, 1) * 255).astype(np.uint8)
            x, y = column * tile, band * (tile + label)
            sheet.paste(Image.fromarray(gray).resize((tile, tile), Image.Resampling.NEAREST).convert("RGB"), (x, y + label))
            region = ["upper left", "centre", "lower right"][band]
            draw.text((x + 7, y + 3), f"{row['index']:02d} | {region} | 56x56 RAW", font=font, fill="white")
            draw.text((x + 7, y + 21), f"display: 0..{high:.0f} DN", font=font, fill="#c8d3df")
    sheet.save(args.output / "native_aperture_comparison.png")
    sheet.crop((0, tile + label, len(rows) * tile, 2 * (tile + label))).save(args.output / "central_native_sweep.png")

    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), constrained_layout=True)
    indices = [row["index"] for row in rows]
    axes[0].plot(indices, [row["raw_percentiles_p0_p50_p90_p99_p999_max"][1] for row in rows], "o-", label="全图中位数")
    axes[0].plot(indices, [row["zones"][4]["peak_dn"] for row in rows], "o-", label="中央平均微像峰值")
    axes[0].set(xlabel="光圈逐次缩小：拍摄编号", ylabel="保存像素值 / DN", title="没有饱和，后两档灰度量化加重")
    axes[0].legend(fontsize=8)
    for key, title in [("half_modulation_width_x_sensor_px", "横向亮核半高宽"),
                       ("half_modulation_width_y_sensor_px", "纵向亮核半高宽")]:
        axes[1].plot(indices, [row["zones"][4][key] for row in rows], "o-", label=title)
    axes[1].set(xlabel="拍摄编号", ylabel="原始像素 / px", title="中央响应亮核收缩（非物理PSF标定）")
    axes[1].legend(fontsize=8)
    for zone_index, zone_label in [(0, "左上"), (2, "右上"), (4, "中央"), (6, "左下"), (8, "右下")]:
        axes[2].plot(indices, [row["zones"][zone_index]["modulation"] for row in rows], "o-", label=zone_label)
    axes[2].set(xlabel="拍摄编号", ylabel="(峰−底)/(峰＋底)", title="多区域均出现微像对比度增强")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2); ax.set_xticks(indices)
    fig.savefig(args.output / "aperture_trends.png", dpi=145)
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(9, 9), constrained_layout=True)
    for ax, zone in zip(axes.ravel(), rows[-1]["zones"]):
        template = np.array(zone["peak_centered_template_dn"])
        # A display normalization only; widths above use actual saved DN.
        normalized = (template - template.min()) / max(np.ptp(template), 1e-6)
        ax.imshow(normalized, cmap="viridis", vmin=0, vmax=1, interpolation="nearest", extent=(-3.5, 3.5, 3.5, -3.5))
        ax.set_xticks([-3, 0, 3]); ax.set_yticks([-3, 0, 3])
        wx, wy = zone["half_modulation_width_x_sensor_px"], zone["half_modulation_width_y_sensor_px"]
        width_text = "超出窗口" if wx is None or wy is None else f"亮核 {wx:.2f} × {wy:.2f} px"
        ax.set_title(width_text)
    fig.suptitle("第07张：九区平均微像，峰值按整数像素居中\n等权平均四种CFA相位；宽度为保存响应半高宽，不能直接换算离焦", fontsize=13)
    fig.savefig(args.output / "smallest_aperture_response9.png", dpi=135)
    plt.close(fig)

    result = {
        "status": "USABLE_RELATIVE_APERTURE_CHECK_NOT_METRIC_GAP_CALIBRATION",
        "source_host": "P16Gen2", "source_remote_directory": "D:\\20261012",
        "local_raw_directory": str(args.raw_dir.resolve()), "source_bytes": sum(row["bytes"] for row in rows),
        "user_declared": {"apertures": "progressively closed; exact f-numbers unknown",
                          "exposure_gain": "believed unchanged by user; values not embedded"},
        "centers_source": str(args.centers.resolve()), "frames": rows,
        "processing": "No demosaic, flat field, inverse gamma, raw interpolation or per-parity gain. Equal CFA parity pooling only for response templates; native previews use one linear display scale per frame.",
        "limitations": [
            "Headerless RAW labels do not certify linearity or embedded acquisition settings.",
            "Last two frames show strong low-level quantization; no known gamma/LUT or matched current dark is available.",
            "Response widths use local minimum-to-peak half modulation and are not an optical PSF or a mechanical gap measurement.",
            "Unknown aperture values prevent comparison to specified theoretical pupil diameter at F8/F16.",
            "Nine-region spot formation does not by itself certify plane parallelism or all 49 pupil channels.",
        ],
    }
    (args.output / "sweep_inspection.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": result["status"], "source_files": len(rows), "bytes": result["source_bytes"]}))


if __name__ == "__main__":
    main()
