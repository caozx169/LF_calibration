from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tifffile as tif


@dataclass(frozen=True)
class ReviewWindow:
    """One ranked bad-pixel review window in local-domain mosaic coordinates."""

    rank: int
    y0: int
    x0: int
    y1: int
    x1: int
    bad_count: int
    bad_fraction: float


def read_check_gray(check_path: Path) -> np.ndarray:
    """Read gray local-domain image from a two-layer check stack or a plain image."""
    check = tif.imread(check_path)
    if check.ndim == 3 and check.shape[0] >= 1:
        gray = check[0]
    elif check.ndim == 2:
        gray = check
    else:
        raise ValueError(f"Unsupported check image shape: {check.shape}")
    return gray.astype(np.float32, copy=False)


def normalize_to_u8(image: np.ndarray) -> np.ndarray:
    """Normalize an image to uint8 using robust percentiles."""
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return np.zeros(image.shape, dtype=np.uint8)
    lo, hi = np.percentile(finite, [1.0, 99.0])
    scaled = np.clip((image - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    return (scaled * 255.0 + 0.5).astype(np.uint8)


def build_integral(mask: np.ndarray) -> np.ndarray:
    """Build an integral image for fast window-count queries."""
    return mask.cumsum(axis=0, dtype=np.int64).cumsum(axis=1, dtype=np.int64)


def integral_sum(summed: np.ndarray, y0: int, x0: int, y1: int, x1: int) -> int:
    """Return bad-pixel count in a half-open rectangle."""
    total = int(summed[y1 - 1, x1 - 1])
    if y0 > 0:
        total -= int(summed[y0 - 1, x1 - 1])
    if x0 > 0:
        total -= int(summed[y1 - 1, x0 - 1])
    if y0 > 0 and x0 > 0:
        total += int(summed[y0 - 1, x0 - 1])
    return total


def rank_windows(mask: np.ndarray, window: int, stride: int, top_k: int, min_distance: int) -> list[ReviewWindow]:
    """Rank non-overlapping-ish windows by bad-pixel density."""
    height, width = mask.shape
    summed = build_integral(mask)
    candidates: list[ReviewWindow] = []
    for y0 in range(0, max(height - window + 1, 1), stride):
        y1 = min(y0 + window, height)
        for x0 in range(0, max(width - window + 1, 1), stride):
            x1 = min(x0 + window, width)
            bad_count = integral_sum(summed, y0, x0, y1, x1)
            area = max((y1 - y0) * (x1 - x0), 1)
            candidates.append(
                ReviewWindow(
                    rank=0,
                    y0=y0,
                    x0=x0,
                    y1=y1,
                    x1=x1,
                    bad_count=bad_count,
                    bad_fraction=float(bad_count / area),
                )
            )

    selected: list[ReviewWindow] = []
    for candidate in sorted(candidates, key=lambda item: (item.bad_count, item.bad_fraction), reverse=True):
        cy = 0.5 * (candidate.y0 + candidate.y1)
        cx = 0.5 * (candidate.x0 + candidate.x1)
        if any(abs(cy - 0.5 * (prev.y0 + prev.y1)) < min_distance and abs(cx - 0.5 * (prev.x0 + prev.x1)) < min_distance for prev in selected):
            continue
        selected.append(
            ReviewWindow(
                rank=len(selected) + 1,
                y0=candidate.y0,
                x0=candidate.x0,
                y1=candidate.y1,
                x1=candidate.x1,
                bad_count=candidate.bad_count,
                bad_fraction=candidate.bad_fraction,
            )
        )
        if len(selected) >= top_k:
            break
    return selected


def overlay_mask(gray_u8: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Create an RGB overlay with bad pixels in red."""
    rgb = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR).astype(np.float32)
    red = np.array([0.0, 0.0, 255.0], dtype=np.float32)
    rgb[mask] = 0.45 * rgb[mask] + 0.55 * red
    return np.clip(rgb, 0, 255).astype(np.uint8)


def write_review(
    gray: np.ndarray,
    mask: np.ndarray,
    windows: list[ReviewWindow],
    outdir: Path,
    check_path: Path,
    mask_path: Path,
) -> None:
    """Write ranked local review crops plus CSV and markdown index."""
    outdir.mkdir(parents=True, exist_ok=True)
    gray_u8 = normalize_to_u8(gray)
    csv_path = outdir / "ranked_windows.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["rank", "y0", "x0", "y1", "x1", "bad_count", "bad_fraction", "overlay_png", "mask_png"])
        for window in windows:
            crop_gray = gray_u8[window.y0 : window.y1, window.x0 : window.x1]
            crop_mask = mask[window.y0 : window.y1, window.x0 : window.x1]
            overlay_path = outdir / f"rank{window.rank:02d}_y{window.y0}_x{window.x0}_overlay.png"
            mask_png_path = outdir / f"rank{window.rank:02d}_y{window.y0}_x{window.x0}_mask.png"
            cv2.imwrite(str(overlay_path), overlay_mask(crop_gray, crop_mask))
            cv2.imwrite(str(mask_png_path), (crop_mask.astype(np.uint8) * 255))
            writer.writerow(
                [
                    window.rank,
                    window.y0,
                    window.x0,
                    window.y1,
                    window.x1,
                    window.bad_count,
                    f"{window.bad_fraction:.8f}",
                    overlay_path.as_posix(),
                    mask_png_path.as_posix(),
                ]
            )

    lines = [
        "# Local Bad-Pixel Review",
        "",
        f"check_stack: `{check_path}`",
        f"mask: `{mask_path}`",
        f"mask_shape: `{tuple(mask.shape)}`",
        f"mask_bad_count: `{int(mask.sum())}`",
        f"mask_bad_fraction: `{float(mask.mean()):.8f}`",
        f"ranked_csv: `{csv_path}`",
        "",
        "## Ranked Windows",
        "",
        "| rank | y0 | x0 | y1 | x1 | bad count | bad fraction | overlay | mask |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for window in windows:
        overlay_name = f"rank{window.rank:02d}_y{window.y0}_x{window.x0}_overlay.png"
        mask_name = f"rank{window.rank:02d}_y{window.y0}_x{window.x0}_mask.png"
        lines.append(
            f"| {window.rank} | {window.y0} | {window.x0} | {window.y1} | {window.x1} | "
            f"{window.bad_count} | {window.bad_fraction:.6f} | "
            f"[overlay]({overlay_name}) | [mask]({mask_name}) |"
        )
    (outdir / "review_index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export ranked local crops from a local-domain bad-pixel mask.")
    parser.add_argument("--check", type=Path, default=Path("debug/v1031/check.tif"))
    parser.add_argument("--mask", type=Path, default=Path("debug/v1031/full img mask.tif"))
    parser.add_argument("--outdir", type=Path, default=Path("debug/v1031/local_badpixel_review"))
    parser.add_argument("--window", type=int, default=288)
    parser.add_argument("--stride", type=int, default=144)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--min-distance", type=int, default=288)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    gray = read_check_gray(args.check)
    mask = tif.imread(args.mask).astype(bool)
    if gray.shape != mask.shape:
        raise ValueError(f"Shape mismatch: check gray {gray.shape}, mask {mask.shape}")
    windows = rank_windows(mask, args.window, args.stride, args.top_k, args.min_distance)
    write_review(gray, mask, windows, args.outdir, args.check, args.mask)


if __name__ == "__main__":
    main()
