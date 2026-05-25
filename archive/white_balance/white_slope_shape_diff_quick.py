from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tifffile


BASE = Path(r"D:\BBNC\Dataset\white_compare")
SRC_1203 = BASE / "20251203_sum" / "slope_map.tif"
SRC_1222 = BASE / "20251222_white" / "slope_map.tif"
OUT_DIR = BASE / "slope_shape_diff"


def sample_fit_data(x: np.ndarray, y: np.ndarray, *, max_samples: int = 2_000_000) -> tuple[np.ndarray, np.ndarray]:
    """Sample common positive finite slope pairs after trimming extreme tails."""
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x_valid = x[mask]
    y_valid = y[mask]
    x_lo, x_hi = np.percentile(x_valid, [1.0, 99.95])
    y_lo, y_hi = np.percentile(y_valid, [1.0, 99.95])
    keep = (x_valid >= x_lo) & (x_valid <= x_hi) & (y_valid >= y_lo) & (y_valid <= y_hi)
    x_fit = x_valid[keep].astype(np.float64)
    y_fit = y_valid[keep].astype(np.float64)
    if x_fit.size > max_samples:
        rng = np.random.default_rng(20260513)
        idx = rng.choice(x_fit.size, size=max_samples, replace=False)
        x_fit = x_fit[idx]
        y_fit = y_fit[idx]
    return x_fit, y_fit


def fit_affine(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Fit y ~= a*x+b and y ~= s*x."""
    x_fit, y_fit = sample_fit_data(x, y)
    design = np.column_stack([x_fit, np.ones_like(x_fit)])
    a, b = np.linalg.lstsq(design, y_fit, rcond=None)[0]
    scale = float(np.dot(x_fit, y_fit) / np.dot(x_fit, x_fit))
    corr = float(np.corrcoef(x_fit, y_fit)[0, 1])
    pred = a * x_fit + b
    return {
        "a": float(a),
        "b": float(b),
        "scale": scale,
        "corr": corr,
        "rmse": float(np.sqrt(np.mean((pred - y_fit) ** 2))),
        "median_abs": float(np.median(np.abs(pred - y_fit))),
        "samples": int(x_fit.size),
    }


def robust_norm_u8(image: np.ndarray, valid: np.ndarray | None = None, q: tuple[float, float] = (1.0, 99.5)) -> np.ndarray:
    """Percentile-normalize an image to uint8."""
    if valid is None:
        valid = np.isfinite(image)
    values = image[valid & np.isfinite(image)]
    lo, hi = np.percentile(values, q)
    norm = np.clip((image - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    return np.rint(norm * 255.0).astype(np.uint8)


def downsample_for_overview(image: np.ndarray, width: int = 1600) -> np.ndarray:
    """Resize an image while preserving aspect ratio."""
    h, w = image.shape[:2]
    scale = width / float(w)
    height = max(1, int(round(h * scale)))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def diverging_bgr(image: np.ndarray, clip: float) -> np.ndarray:
    """Render signed residuals with white near zero, red positive, blue negative."""
    t = np.clip(image / (clip + 1e-6), -1.0, 1.0)
    out = np.full((*image.shape, 3), 255.0, dtype=np.float32)
    pos = t > 0
    neg = t < 0
    out[pos, 0] = 255.0 * (1.0 - t[pos])
    out[pos, 1] = 255.0 * (1.0 - t[pos])
    out[pos, 2] = 255.0
    out[neg, 0] = 255.0
    out[neg, 1] = 255.0 * (1.0 + t[neg])
    out[neg, 2] = 255.0 * (1.0 + t[neg])
    return np.clip(out, 0, 255).astype(np.uint8)


def valid_box_filter(values: np.ndarray, valid: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute local valid mean and variance using normalized box filtering."""
    kernel = (window, window)
    valid_f = valid.astype(np.float32)
    weight = cv2.boxFilter(valid_f, ddepth=-1, ksize=kernel, normalize=False, borderType=cv2.BORDER_REFLECT)
    sum_v = cv2.boxFilter(np.where(valid, values, 0.0).astype(np.float32), ddepth=-1, ksize=kernel, normalize=False, borderType=cv2.BORDER_REFLECT)
    sum_v2 = cv2.boxFilter(np.where(valid, values * values, 0.0).astype(np.float32), ddepth=-1, ksize=kernel, normalize=False, borderType=cv2.BORDER_REFLECT)
    mean = sum_v / np.maximum(weight, 1.0)
    var = sum_v2 / np.maximum(weight, 1.0) - mean * mean
    var = np.maximum(var, 1e-6)
    return mean.astype(np.float32), var.astype(np.float32)


def local_z(values: np.ndarray, valid: np.ndarray, window: int) -> np.ndarray:
    """Compute local z-score after removing local offset and scale."""
    mean, var = valid_box_filter(values, valid, window)
    z = (values - mean) / np.sqrt(var)
    z[~valid] = 0.0
    return z.astype(np.float32)


def label_panel(img: np.ndarray, text: str) -> np.ndarray:
    """Add a compact label band to a panel image."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    band = np.full((30, img.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(band, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 20, 20), 1, cv2.LINE_AA)
    return np.vstack([band, img])


def modulo_template_normalize(values: np.ndarray, valid: np.ndarray, period: int = 9) -> tuple[np.ndarray, np.ndarray]:
    """Normalize by robust statistics at each local MLA modulo position."""
    norm = np.zeros(values.shape, dtype=np.float32)
    template_median = np.zeros((period, period), dtype=np.float32)
    template_scale = np.ones((period, period), dtype=np.float32)
    for ry in range(period):
        for rx in range(period):
            sub = values[ry::period, rx::period]
            sub_valid = valid[ry::period, rx::period]
            vals = sub[sub_valid & np.isfinite(sub)]
            if vals.size == 0:
                continue
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            scale = max(1.4826 * mad, 1e-3)
            template_median[ry, rx] = med
            template_scale[ry, rx] = scale
            norm_sub = norm[ry::period, rx::period]
            norm_sub[:] = (sub - med) / scale
            norm_sub[~sub_valid] = 0.0
    return norm, template_median


def highpass(values: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Remove broad low-frequency trends with Gaussian blur."""
    v = np.where(valid, values, 0.0).astype(np.float32)
    w = valid.astype(np.float32)
    blur_v = cv2.GaussianBlur(v, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)
    blur_w = cv2.GaussianBlur(w, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)
    low = blur_v / np.maximum(blur_w, 1e-6)
    hp = values - low
    hp[~valid] = 0.0
    return hp.astype(np.float32)


def find_regions(score: np.ndarray, valid: np.ndarray, *, top_k: int, threshold_q: float, dilation: int) -> list[dict[str, int]]:
    """Find top residual clusters."""
    values = score[valid & np.isfinite(score)]
    threshold = float(np.percentile(values, threshold_q))
    high = (score >= threshold) & valid
    kernel = np.ones((dilation, dilation), dtype=np.uint8)
    clustered = cv2.dilate(high.astype(np.uint8), kernel, iterations=1) > 0
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clustered.astype(np.uint8), connectivity=8)
    regions = []
    for label in range(1, n_labels):
        x, y, w, h, _ = stats[label]
        count = int(high[y : y + h, x : x + w].sum())
        energy = float(score[y : y + h, x : x + w][high[y : y + h, x : x + w]].sum()) if count else 0.0
        if count < 25:
            continue
        regions.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h), "count": count, "energy": int(round(energy))})
    return sorted(regions, key=lambda item: (item["count"], item["energy"]), reverse=True)[:top_k]


def expand_bbox(region: dict[str, int], shape: tuple[int, int], pad: int = 96, max_side: int = 420) -> tuple[int, int, int, int]:
    """Expand a region bbox for visual inspection."""
    h, w = shape
    cy = region["y"] + region["h"] // 2
    cx = region["x"] + region["w"] // 2
    side = min(max(region["h"], region["w"]) + 2 * pad, max_side)
    side = max(side, 160)
    y0 = max(0, cy - side // 2)
    x0 = max(0, cx - side // 2)
    y1 = min(h, y0 + side)
    x1 = min(w, x0 + side)
    y0 = max(0, y1 - side)
    x0 = max(0, x1 - side)
    return y0, y1, x0, x1


def make_crop_sheets(
    regions: list[dict[str, int]],
    slope_1203_u8: np.ndarray,
    slope_1222_u8: np.ndarray,
    signed_residual: np.ndarray,
    local_diff: np.ndarray,
    *,
    residual_clip: float,
    local_clip: float,
    out_dir: Path,
) -> list[dict[str, object]]:
    """Write inspection sheets for top residual regions."""
    rows = []
    for idx, region in enumerate(regions, start=1):
        y0, y1, x0, x1 = expand_bbox(region, signed_residual.shape)
        p1203 = label_panel(slope_1203_u8[y0:y1, x0:x1], "1203 slope normalized")
        p1222 = label_panel(slope_1222_u8[y0:y1, x0:x1], "1222 affine-mapped normalized")
        psigned = label_panel(diverging_bgr(signed_residual[y0:y1, x0:x1], residual_clip), "affine residual: red=1203 higher, blue=1222 higher")
        plocal = label_panel(diverging_bgr(local_diff[y0:y1, x0:x1], local_clip), "local-z diff: red=1203 shape higher, blue=1222")
        sep = np.full((p1203.shape[0], 8, 3), 255, dtype=np.uint8)
        sheet = np.hstack([p1203, sep, p1222, sep, psigned, sep, plocal])
        path = out_dir / f"shape_residual_{idx:02d}_y{y0}-{y1}_x{x0}-{x1}.png"
        cv2.imwrite(str(path), sheet)
        rows.append(
            {
                "rank": idx,
                "path": path,
                "bbox": (y0, y1, x0, x1),
                "count": region["count"],
                "energy": region["energy"],
                "mean_abs_affine_residual": float(np.mean(np.abs(signed_residual[y0:y1, x0:x1]))),
                "mean_abs_local_z_diff": float(np.mean(np.abs(local_diff[y0:y1, x0:x1]))),
            }
        )
    return rows


def make_method_overview(name: str, diff: np.ndarray, valid: np.ndarray, out_dir: Path) -> tuple[Path, float]:
    """Write a diverging overview for one signed diff map."""
    clip = float(np.percentile(np.abs(diff[valid & np.isfinite(diff)]), 99.5))
    path = out_dir / f"{name}_overview.png"
    cv2.imwrite(str(path), label_panel(downsample_for_overview(diverging_bgr(diff, clip)), name))
    return path, clip


def fmt(value: float) -> str:
    """Format float for markdown."""
    return f"{value:.6g}" if np.isfinite(value) else "nan"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=181)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--threshold-q", type=float, default=99.98)
    parser.add_argument("--dilation", type=int, default=31)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    slope_1203 = tifffile.imread(SRC_1203).astype(np.float32)
    slope_1222 = tifffile.imread(SRC_1222).astype(np.float32)
    valid = np.isfinite(slope_1203) & np.isfinite(slope_1222) & (slope_1203 > 0) & (slope_1222 > 0)

    fit = fit_affine(slope_1222, slope_1203)
    mapped_1222 = (fit["a"] * slope_1222 + fit["b"]).astype(np.float32)
    signed_residual = (slope_1203 - mapped_1222).astype(np.float32)
    signed_residual[~valid] = 0.0
    abs_residual = np.abs(signed_residual)
    residual_clip = float(np.percentile(abs_residual[valid], 99.5))

    slope_1203_u8 = robust_norm_u8(slope_1203, valid)
    slope_1222_u8 = robust_norm_u8(mapped_1222, valid)
    overview = np.hstack(
        [
            label_panel(downsample_for_overview(slope_1203_u8), "1203 slope"),
            label_panel(downsample_for_overview(slope_1222_u8), "1222 affine-mapped"),
            label_panel(downsample_for_overview(diverging_bgr(signed_residual, residual_clip)), "signed affine residual"),
        ]
    )
    overview_path = OUT_DIR / "slope_affine_residual_overview.png"
    cv2.imwrite(str(overview_path), overview)

    z_1203 = local_z(slope_1203, valid, args.window)
    z_1222 = local_z(slope_1222, valid, args.window)
    local_diff = (z_1203 - z_1222).astype(np.float32)
    local_diff[~valid] = 0.0
    local_abs = np.abs(local_diff)
    local_clip = float(np.percentile(local_abs[valid], 99.5))
    local_overview = label_panel(downsample_for_overview(diverging_bgr(local_diff, local_clip)), f"local-z shape diff, window={args.window}")
    local_overview_path = OUT_DIR / f"slope_local_z_diff_overview_w{args.window}.png"
    cv2.imwrite(str(local_overview_path), local_overview)

    mod_1203, template_1203 = modulo_template_normalize(slope_1203, valid, period=9)
    mod_1222, template_1222 = modulo_template_normalize(slope_1222, valid, period=9)
    modulo_diff = (mod_1203 - mod_1222).astype(np.float32)
    modulo_diff[~valid] = 0.0
    modulo_overview_path, modulo_clip = make_method_overview("modulo_9x9_template_shape_diff", modulo_diff, valid, OUT_DIR)

    hp_1203 = highpass(slope_1203, valid, sigma=64.0)
    hp_1222 = highpass(slope_1222, valid, sigma=64.0)
    hp_fit = fit_affine(hp_1222, hp_1203)
    hp_diff = (hp_1203 - (hp_fit["a"] * hp_1222 + hp_fit["b"])).astype(np.float32)
    hp_diff[~valid] = 0.0
    hp_overview_path, hp_clip = make_method_overview("highpass_affine_shape_diff_sigma64", hp_diff, valid, OUT_DIR)

    score = local_abs
    regions = find_regions(score, valid, top_k=args.top_k, threshold_q=args.threshold_q, dilation=args.dilation)
    rows = make_crop_sheets(
        regions,
        slope_1203_u8,
        slope_1222_u8,
        signed_residual,
        local_diff,
        residual_clip=residual_clip,
        local_clip=local_clip,
        out_dir=OUT_DIR,
    )

    lines = [
        "# 1203 vs 1222 Slope Shape Difference",
        "",
        "Inputs are isolated white-compare `slope_map.tif` assets. Production configs/assets are not modified.",
        "",
        "## Method",
        "",
        "1. Fit a global affine mapping `slope_1203 ~= a * slope_1222 + b` on common positive finite pixels after trimming tails.",
        "2. Visualize signed residual `slope_1203 - (a * slope_1222 + b)`.",
        f"3. Compute local z-score maps with a `{args.window} x {args.window}` valid box window, then visualize `z_1203 - z_1222` to remove local offset and scale.",
        "",
        "## Fit",
        "",
        f"- samples: `{fit['samples']}`",
        f"- affine: `slope_1203 ~= {fmt(fit['a'])} * slope_1222 + {fmt(fit['b'])}`",
        f"- scale-only: `slope_1203 ~= {fmt(fit['scale'])} * slope_1222`",
        f"- corr: `{fmt(fit['corr'])}`",
        f"- affine RMSE / median abs: `{fmt(fit['rmse'])}` / `{fmt(fit['median_abs'])}`",
        f"- signed residual clip p99.5(abs): `{fmt(residual_clip)}`",
        f"- local-z diff clip p99.5(abs): `{fmt(local_clip)}`",
        "",
        "## Images",
        "",
        f"- [{overview_path.name}]({overview_path.name})",
        f"- [{local_overview_path.name}]({local_overview_path.name})",
        f"- [{modulo_overview_path.name}]({modulo_overview_path.name})",
        f"- [{hp_overview_path.name}]({hp_overview_path.name})",
        "",
        "## Alternative Shape Normalizations",
        "",
        f"- 9x9 modulo-template diff clip p99.5(abs): `{fmt(modulo_clip)}`",
        f"- high-pass affine diff clip p99.5(abs): `{fmt(hp_clip)}`",
        f"- high-pass fit: `hp_1203 ~= {fmt(hp_fit['a'])} * hp_1222 + {fmt(hp_fit['b'])}`, corr `{fmt(hp_fit['corr'])}`",
        "",
        "The modulo-template view removes the average local MLA footprint per `(y mod 9, x mod 9)` position and is usually the most direct view of local shape/outlier differences.",
        "",
        "## Top Local Shape Difference Crops",
        "",
        "| rank | crop | bbox y0-y1/x0-x1 | high-pixel count | mean abs affine residual | mean abs local-z diff |",
        "|---:|---|---|---:|---:|---:|",
    ]
    for row in rows:
        y0, y1, x0, x1 = row["bbox"]
        path = Path(row["path"])
        lines.append(
            f"| {row['rank']} | [{path.name}]({path.name}) | {y0}-{y1} / {x0}-{x1} | "
            f"{row['count']} | {fmt(row['mean_abs_affine_residual'])} | {fmt(row['mean_abs_local_z_diff'])} |"
        )
    report_path = OUT_DIR / "slope_shape_diff_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {report_path}")


if __name__ == "__main__":
    main()
