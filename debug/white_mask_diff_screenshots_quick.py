from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile


BASE = Path(r"D:\BBNC\Dataset\white_compare")
GROUP_1203 = BASE / "20251203_sum"
GROUP_1222 = BASE / "20251222_white"
GROUP_1222_SCALED = BASE / "mask_threshold_scale" / "1222_threshold_scale_fit"
OUT_DIR = BASE / "mask_diff_screenshots"


def load_mask(group_dir: Path) -> np.ndarray:
    """Load a full image mask as bool."""
    return tifffile.imread(group_dir / "full_img_mask.tif").astype(bool)


def load_check(group_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load patch-stack check gray image and mask."""
    check = tifffile.imread(group_dir / "patch_stack_check.tif").astype(np.float32)
    return check[0], check[1].astype(bool)


def max_pool_binary(mask: np.ndarray, block: int) -> np.ndarray:
    """Max-pool a binary image for sparse overview rendering."""
    h = (mask.shape[0] // block) * block
    w = (mask.shape[1] // block) * block
    pooled = mask[:h, :w].reshape(h // block, block, w // block, block).max(axis=(1, 3))
    return pooled


def write_overview(name: str, mask_a: np.ndarray, mask_b: np.ndarray, out_dir: Path) -> Path:
    """Write a sparse whole-mask diff overview."""
    only_b = mask_b & ~mask_a
    only_a = mask_a & ~mask_b
    both = mask_a & mask_b
    block = 9
    pooled_a = max_pool_binary(only_a, block)
    pooled_b = max_pool_binary(only_b, block)
    pooled_both = max_pool_binary(both, block)
    img = np.zeros((*pooled_a.shape, 3), dtype=np.uint8)
    img[pooled_both] = (80, 80, 80)
    img[pooled_a] = (255, 180, 0)
    img[pooled_b] = (0, 60, 255)
    img[pooled_a & pooled_b] = (255, 255, 255)
    path = out_dir / f"{name}_overview_maxpool9.png"
    cv2.imwrite(str(path), img)
    return path


def color_overlay(gray: np.ndarray, mask: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    """Render one grayscale crop with red mask overlay."""
    crop = np.clip(gray[y0:y1, x0:x1], 0.0, 1.0)
    base = np.rint(crop * 255.0).astype(np.uint8)
    rgb = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR).astype(np.float32)
    local_mask = mask[y0:y1, x0:x1]
    red = np.array([0.0, 0.0, 255.0], dtype=np.float32)
    rgb[local_mask] = 0.45 * rgb[local_mask] + 0.55 * red
    return np.clip(rgb, 0, 255).astype(np.uint8)


def diff_panel(mask_a: np.ndarray, mask_b: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    """Render mask diff crop: cyan=A-only, red=B-only, gray=both."""
    a = mask_a[y0:y1, x0:x1]
    b = mask_b[y0:y1, x0:x1]
    img = np.zeros((*a.shape, 3), dtype=np.uint8)
    img[a & b] = (110, 110, 110)
    img[a & ~b] = (255, 180, 0)
    img[b & ~a] = (0, 60, 255)
    return img


def label_panel(img: np.ndarray, text: str) -> np.ndarray:
    """Add a compact label band to a panel."""
    band = np.full((28, img.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(band, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
    return np.vstack([band, img])


def find_regions(diff: np.ndarray, *, top_k: int, dilation: int, min_pixels: int) -> list[dict[str, int]]:
    """Find clustered high-difference regions using dilated connected components."""
    kernel = np.ones((dilation, dilation), dtype=np.uint8)
    clustered = cv2.dilate(diff.astype(np.uint8), kernel, iterations=1) > 0
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(clustered.astype(np.uint8), connectivity=8)
    regions = []
    for label in range(1, labels_count):
        x, y, w, h, _ = stats[label]
        original_count = int(diff[y : y + h, x : x + w].sum())
        if original_count < min_pixels:
            continue
        regions.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h), "count": original_count})
    return sorted(regions, key=lambda item: item["count"], reverse=True)[:top_k]


def expanded_bbox(region: dict[str, int], shape: tuple[int, int], pad: int, max_side: int) -> tuple[int, int, int, int]:
    """Expand and constrain a region bbox."""
    h, w = shape
    cy = region["y"] + region["h"] // 2
    cx = region["x"] + region["w"] // 2
    side = min(max(max(region["h"], region["w"]) + 2 * pad, 96), max_side)
    y0 = max(0, cy - side // 2)
    x0 = max(0, cx - side // 2)
    y1 = min(h, y0 + side)
    x1 = min(w, x0 + side)
    y0 = max(0, y1 - side)
    x0 = max(0, x1 - side)
    return y0, y1, x0, x1


def make_sheet(
    name: str,
    regions: list[dict[str, int]],
    gray_a: np.ndarray,
    mask_a: np.ndarray,
    gray_b: np.ndarray,
    mask_b: np.ndarray,
    out_dir: Path,
) -> list[dict[str, object]]:
    """Write per-region sheets and return metadata rows."""
    rows = []
    for idx, region in enumerate(regions, start=1):
        y0, y1, x0, x1 = expanded_bbox(region, mask_a.shape, pad=72, max_side=360)
        panel_a = label_panel(color_overlay(gray_a, mask_a, y0, y1, x0, x1), "1203 patch-stack + mask")
        panel_b = label_panel(color_overlay(gray_b, mask_b, y0, y1, x0, x1), "1222 patch-stack + mask")
        panel_diff = label_panel(diff_panel(mask_a, mask_b, y0, y1, x0, x1), "diff: cyan=1203-only, red=1222-only, gray=both")
        sep = np.full((panel_a.shape[0], 8, 3), 255, dtype=np.uint8)
        sheet = np.hstack([panel_a, sep, panel_b, sep, panel_diff])
        path = out_dir / f"{name}_{idx:02d}_y{y0}-{y1}_x{x0}-{x1}.png"
        cv2.imwrite(str(path), sheet)
        rows.append(
            {
                "rank": idx,
                "path": path,
                "bbox": (y0, y1, x0, x1),
                "cluster_count": region["count"],
                "1203_count": int(mask_a[y0:y1, x0:x1].sum()),
                "1222_count": int(mask_b[y0:y1, x0:x1].sum()),
                "xor_count": int(np.logical_xor(mask_a[y0:y1, x0:x1], mask_b[y0:y1, x0:x1]).sum()),
            }
        )
    return rows


def write_index(
    rows: dict[str, list[dict[str, object]]],
    overview_paths: list[Path],
    out_dir: Path,
) -> None:
    """Write a markdown index for generated screenshots."""
    lines = [
        "# White Mask Diff Screenshots",
        "",
        "Colors in diff panels: cyan = 1203-only, red = 1222-only, gray = both.",
        "Each crop uses local-domain `patch_stack_check.tif`, not raw sensor coordinates.",
        "",
        "## Overviews",
        "",
    ]
    for path in overview_paths:
        lines.append(f"- [{path.name}]({path.name})")
    for name, items in rows.items():
        lines.extend(["", f"## {name}", "", "| rank | crop | bbox y0-y1/x0-x1 | cluster_count | 1203_count | 1222_count | xor_count |", "|---:|---|---|---:|---:|---:|---:|"])
        for item in items:
            path = Path(item["path"])
            y0, y1, x0, x1 = item["bbox"]
            lines.append(
                f"| {item['rank']} | [{path.name}]({path.name}) | "
                f"{y0}-{y1} / {x0}-{x1} | {item['cluster_count']} | "
                f"{item['1203_count']} | {item['1222_count']} | {item['xor_count']} |"
            )
    (out_dir / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--dilation", type=int, default=25)
    parser.add_argument("--min-pixels", type=int, default=20)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mask_1203 = load_mask(GROUP_1203)
    mask_1222 = load_mask(GROUP_1222)
    gray_1203, check_mask_1203 = load_check(GROUP_1203)
    gray_1222, check_mask_1222 = load_check(GROUP_1222)

    if not np.array_equal(mask_1203, check_mask_1203):
        print("[warn] 1203 full_img_mask differs from patch_stack_check mask layer")
    if not np.array_equal(mask_1222, check_mask_1222):
        print("[warn] 1222 full_img_mask differs from patch_stack_check mask layer")

    overview_paths = [write_overview("original_1222_vs_1203", mask_1203, mask_1222, OUT_DIR)]
    rows: dict[str, list[dict[str, object]]] = {}

    categories = {
        "original_xor": np.logical_xor(mask_1203, mask_1222),
        "original_1222_only": mask_1222 & ~mask_1203,
        "original_1203_only": mask_1203 & ~mask_1222,
    }
    for name, diff in categories.items():
        regions = find_regions(diff, top_k=args.top_k, dilation=args.dilation, min_pixels=args.min_pixels)
        rows[name] = make_sheet(name, regions, gray_1203, mask_1203, gray_1222, mask_1222, OUT_DIR)

    if (GROUP_1222_SCALED / "full_img_mask.tif").exists() and (GROUP_1222_SCALED / "patch_stack_check.tif").exists():
        mask_scaled = load_mask(GROUP_1222_SCALED)
        gray_scaled, _ = load_check(GROUP_1222_SCALED)
        overview_paths.append(write_overview("threshold_scaled_1222_vs_1203", mask_1203, mask_scaled, OUT_DIR))
        scaled_categories = {
            "threshold_scaled_xor": np.logical_xor(mask_1203, mask_scaled),
            "threshold_scaled_1222_only": mask_scaled & ~mask_1203,
            "threshold_scaled_1203_only": mask_1203 & ~mask_scaled,
        }
        for name, diff in scaled_categories.items():
            regions = find_regions(diff, top_k=max(4, args.top_k // 2), dilation=args.dilation, min_pixels=args.min_pixels)
            rows[name] = make_sheet(name, regions, gray_1203, mask_1203, gray_scaled, mask_scaled, OUT_DIR)

    write_index(rows, overview_paths, OUT_DIR)
    print(f"[write] {OUT_DIR / 'index.md'}")


if __name__ == "__main__":
    main()
