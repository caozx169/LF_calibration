from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import tifffile as tif


def normalize_patch(patch: np.ndarray) -> np.ndarray:
    finite = patch[np.isfinite(patch)]
    if finite.size == 0:
        return np.zeros((*patch.shape, 3), dtype=np.uint8)
    lo, hi = np.percentile(finite, [1, 99])
    gray = np.clip((patch - lo) / (hi - lo + 1e-8), 0.0, 1.0)
    gray = (gray * 255.0 + 0.5).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def overlay_mask(image_bgr: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> np.ndarray:
    out = image_bgr.copy()
    color_arr = np.asarray(color, dtype=np.float32)
    idx = mask.astype(bool)
    out[idx] = ((1.0 - alpha) * out[idx].astype(np.float32) + alpha * color_arr).astype(np.uint8)
    return out


def draw_cross(image: np.ndarray, y: int, x: int, color: tuple[int, int, int]) -> None:
    cv2.drawMarker(image, (x, y), color, markerType=cv2.MARKER_CROSS, markerSize=11, thickness=1)


def crop_bounds(y: int, x: int, shape: tuple[int, int], size: int) -> tuple[slice, slice, int, int]:
    half = size // 2
    h, w = shape
    y0 = max(0, min(h - size, y - half))
    x0 = max(0, min(w - size, x - half))
    y1 = min(h, y0 + size)
    x1 = min(w, x0 + size)
    return slice(y0, y1), slice(x0, x1), y0, x0


def component_centers(mask: np.ndarray, *, min_area: int, max_items: int) -> list[tuple[int, int, int]]:
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    comps: list[tuple[int, int, int]] = []
    for label in range(1, n_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        cx, cy = centroids[label]
        comps.append((area, int(round(cy)), int(round(cx))))
    comps.sort(reverse=True)
    return comps[:max_items]


def make_review_images(
    slope: np.ndarray,
    old_mask: np.ndarray,
    new_mask: np.ndarray,
    centers: list[tuple[int, int, int]],
    outdir: Path,
    *,
    prefix: str,
    crop_size: int,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    tiles = []
    labels = []
    for idx, (area, y, x) in enumerate(centers):
        ys, xs, y0, x0 = crop_bounds(y, x, slope.shape, crop_size)
        slope_patch = np.asarray(slope[ys, xs], dtype=np.float32)
        old_patch = np.asarray(old_mask[ys, xs]) > 0
        new_patch = np.asarray(new_mask[ys, xs]) > 0
        new_only_patch = new_patch & ~old_patch
        old_only_patch = old_patch & ~new_patch
        both_patch = old_patch & new_patch

        image = normalize_patch(slope_patch)
        image = overlay_mask(image, both_patch, (0, 200, 255), 0.45)
        image = overlay_mask(image, old_only_patch, (255, 0, 0), 0.45)
        image = overlay_mask(image, new_only_patch, (0, 0, 255), 0.45)
        draw_cross(image, y - y0, x - x0, (0, 255, 0))
        cv2.putText(
            image,
            f"{idx:02d} area={area} y={y} x={x}",
            (4, 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        path = outdir / f"{prefix}_{idx:02d}_y{y}_x{x}_area{area}.png"
        cv2.imwrite(str(path), image)
        tiles.append(image)
        labels.append(path.name)

    if not tiles:
        return
    n_cols = 5
    n_rows = int(np.ceil(len(tiles) / n_cols))
    h, w = tiles[0].shape[:2]
    sheet = np.zeros((n_rows * h, n_cols * w, 3), dtype=np.uint8)
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, n_cols)
        sheet[r * h : (r + 1) * h, c * w : (c + 1) * w] = tile
    cv2.imwrite(str(outdir / f"{prefix}_contact_sheet.png"), sheet)
    (outdir / f"{prefix}_items.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    args.outdir.mkdir(parents=True, exist_ok=True)
    slope = tif.memmap(args.slope)
    old_mla = tif.memmap(args.old_mla) > 0
    new_mla = tif.memmap(args.new_mla) > 0
    old_pixel = tif.memmap(args.old_pixel) > 0
    new_pixel = tif.memmap(args.new_pixel) > 0

    mla_new_only = new_mla & ~old_mla
    pixel_new_only = new_pixel & ~old_pixel
    pixel_new_only_without_new_mla = pixel_new_only & ~new_mla

    mla_centers = component_centers(mla_new_only, min_area=args.mla_min_area, max_items=args.max_items)
    pixel_centers = component_centers(pixel_new_only_without_new_mla, min_area=args.pixel_min_area, max_items=args.max_items)

    make_review_images(
        slope,
        old_mla,
        new_mla,
        mla_centers,
        args.outdir / "mla_new_only",
        prefix="mla_new",
        crop_size=args.crop_size,
    )
    make_review_images(
        slope,
        old_pixel,
        new_pixel,
        pixel_centers,
        args.outdir / "pixel_new_only",
        prefix="pixel_new",
        crop_size=args.crop_size,
    )

    summary = [
        "# Local review summary",
        "",
        "Overlay colors:",
        "red: new-only mask",
        "blue: old-only mask",
        "yellow/cyan: overlap",
        "green cross: selected component centroid",
        "",
        f"mla_new_only_fraction: {float(mla_new_only.mean())}",
        f"pixel_new_only_fraction: {float(pixel_new_only.mean())}",
        f"pixel_new_only_without_new_mla_fraction: {float(pixel_new_only_without_new_mla.mean())}",
        f"mla_components_saved: {len(mla_centers)}",
        f"pixel_components_saved: {len(pixel_centers)}",
        "",
        "MLA components: area,y,x",
    ]
    summary.extend(f"{area},{y},{x}" for area, y, x in mla_centers)
    summary.extend(["", "Pixel components: area,y,x"])
    summary.extend(f"{area},{y},{x}" for area, y, x in pixel_centers)
    (args.outdir / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Make local crop reviews for new-only defect masks.")
    parser.add_argument("--slope", required=True, type=Path)
    parser.add_argument("--old-mla", required=True, type=Path)
    parser.add_argument("--new-mla", required=True, type=Path)
    parser.add_argument("--old-pixel", required=True, type=Path)
    parser.add_argument("--new-pixel", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--crop-size", type=int, default=108)
    parser.add_argument("--max-items", type=int, default=30)
    parser.add_argument("--mla-min-area", type=int, default=20)
    parser.add_argument("--pixel-min-area", type=int, default=2)
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
