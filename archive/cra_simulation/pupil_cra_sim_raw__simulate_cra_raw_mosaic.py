from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.preprocess.view_sampling import build_lattice_sampling_maps


def flat_top_circular_pupil(
    x: np.ndarray,
    y: np.ndarray,
    *,
    radius: float,
    edge_width_px: float,
) -> np.ndarray:
    """Circular pupil with a flat top and a narrow smooth edge."""
    r = np.sqrt(x * x + y * y)
    half_edge = max(edge_width_px, 1e-6) / 2.0
    inner = max(radius - half_edge, 0.0)
    outer = radius + half_edge
    t = np.clip((r - inner) / max(outer - inner, 1e-6), 0.0, 1.0)
    smooth = t * t * (3.0 - 2.0 * t)
    return 1.0 - smooth


def build_centers(grid_h: int, grid_w: int, patch_size: int) -> np.ndarray:
    """Build a regular synthetic MLA center grid in raw-pixel coordinates."""
    ys = (np.arange(grid_h, dtype=np.float32) + 0.5) * float(patch_size) - 0.5
    xs = (np.arange(grid_w, dtype=np.float32) + 0.5) * float(patch_size) - 0.5
    center_y, center_x = np.meshgrid(ys, xs, indexing="ij")
    return np.stack([center_y, center_x], axis=-1).astype(np.float32)


def robust_u8(image: np.ndarray, *, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return np.zeros(image.shape, dtype=np.uint8)
    if lo is None or hi is None:
        lo, hi = np.percentile(finite, [1.0, 99.0])
    if hi <= lo:
        hi = lo + 1.0
    return np.rint(np.clip((image - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)


def write_contact_sheet(views: np.ndarray, *, nnum: int, output_path: Path, common_scale: bool) -> None:
    tile_w = 180
    tile_h = 140
    label_h = 20
    margin = 10
    sheet = Image.new(
        "RGB",
        (nnum * tile_w + (nnum + 1) * margin, nnum * (tile_h + label_h) + (nnum + 1) * margin),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    lo: float | None = None
    hi: float | None = None
    if common_scale:
        finite = views[np.isfinite(views)]
        lo, hi = np.percentile(finite, [1.0, 99.0])
    for idx in range(nnum * nnum):
        v, u = np.unravel_index(idx, (nnum, nnum))
        x0 = margin + u * (tile_w + margin)
        y0 = margin + v * (tile_h + label_h + margin)
        tile = Image.fromarray(robust_u8(views[idx], lo=lo, hi=hi), mode="L")
        tile = tile.resize((tile_w, tile_h), Image.Resampling.BILINEAR).convert("RGB")
        sheet.paste(tile, (x0, y0 + label_h))
        draw.text((x0, y0), f"v={v - nnum // 2}, u={u - nnum // 2}", fill=(0, 0, 0))
    sheet.save(output_path)


def write_raw_overview(raw: np.ndarray, output_path: Path) -> None:
    finite = raw[np.isfinite(raw)]
    lo, hi = np.percentile(finite, [1.0, 99.0])
    image = Image.fromarray(robust_u8(raw, lo=lo, hi=hi), mode="L")
    scale = max(raw.shape) // 720
    if scale > 1:
        image = image.resize((raw.shape[1] // scale, raw.shape[0] // scale), Image.Resampling.BILINEAR)
    image.convert("RGB").save(output_path)


def write_raw_patch_sheet(raw: np.ndarray, centers: np.ndarray, *, patch_size: int, output_path: Path) -> None:
    half = patch_size // 2
    selected = {
        "top_left": (0, 0),
        "top_mid": (0, centers.shape[1] // 2),
        "top_right": (0, centers.shape[1] - 1),
        "mid_left": (centers.shape[0] // 2, 0),
        "center": (centers.shape[0] // 2, centers.shape[1] // 2),
        "mid_right": (centers.shape[0] // 2, centers.shape[1] - 1),
        "bottom_left": (centers.shape[0] - 1, 0),
        "bottom_mid": (centers.shape[0] - 1, centers.shape[1] // 2),
        "bottom_right": (centers.shape[0] - 1, centers.shape[1] - 1),
    }
    sheet = Image.new("RGB", (3 * 180 + 4 * 10, 3 * 180 + 4 * 30), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (name, (r, c)) in enumerate(selected.items()):
        y = int(round(float(centers[r, c, 0])))
        x = int(round(float(centers[r, c, 1])))
        patch = raw[y - half : y + half + 1, x - half : x + half + 1]
        tile = Image.fromarray(robust_u8(patch), mode="L").resize((180, 180), Image.Resampling.BILINEAR).convert("RGB")
        row, col = divmod(k, 3)
        x0 = 10 + col * (180 + 10)
        y0 = 10 + row * (180 + 30)
        sheet.paste(tile, (x0, y0 + 20))
        draw.text((x0, y0), f"{name} r={r} c={c}", fill=(0, 0, 0))
    sheet.save(output_path)


def simulate_raw_mosaic(
    *,
    grid_h: int,
    grid_w: int,
    patch_size: int,
    pupil_radius_px: float,
    edge_width_px: float,
    cra_scale_strength: float,
    cra_shift_strength_px: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Simulate a raw MLA mosaic with field-angle-dependent CRA."""
    centers = build_centers(grid_h, grid_w, patch_size)
    yy = np.arange(patch_size, dtype=np.float32) - (patch_size - 1) / 2.0
    xx = np.arange(patch_size, dtype=np.float32) - (patch_size - 1) / 2.0
    local_y, local_x = np.meshgrid(yy, xx, indexing="ij")

    field_y = (np.arange(grid_h, dtype=np.float32) - (grid_h - 1) / 2.0) / max((grid_h - 1) / 2.0, 1.0)
    field_x = (np.arange(grid_w, dtype=np.float32) - (grid_w - 1) / 2.0) / max((grid_w - 1) / 2.0, 1.0)
    fy, fx = np.meshgrid(field_y, field_x, indexing="ij")

    scale_x = 1.0 + cra_scale_strength * fx
    scale_y = 1.0 + cra_scale_strength * fy
    shift_x = cra_shift_strength_px * fx
    shift_y = cra_shift_strength_px * fy

    local_x = (local_x[None, None, :, :] - shift_x[:, :, None, None]) / scale_x[:, :, None, None]
    local_y = (local_y[None, None, :, :] - shift_y[:, :, None, None]) / scale_y[:, :, None, None]
    patches = flat_top_circular_pupil(
        local_x,
        local_y,
        radius=pupil_radius_px,
        edge_width_px=edge_width_px,
    ).astype(np.float32)

    raw = patches.transpose(0, 2, 1, 3).reshape(grid_h * patch_size, grid_w * patch_size)
    stats = {
        "scale_x_min": float(scale_x.min()),
        "scale_x_max": float(scale_x.max()),
        "scale_y_min": float(scale_y.min()),
        "scale_y_max": float(scale_y.max()),
        "shift_x_min": float(shift_x.min()),
        "shift_x_max": float(shift_x.max()),
        "shift_y_min": float(shift_y.min()),
        "shift_y_max": float(shift_y.max()),
    }
    return raw, centers, stats


def remap_views(
    raw: np.ndarray,
    centers: np.ndarray,
    *,
    nnum: int,
    crop_h: int,
    crop_w: int,
    flip_h: bool,
    flip_w: bool,
) -> np.ndarray:
    viewidxs = np.arange(1, nnum * nnum + 1, dtype=np.int32)
    dvs = np.ceil(viewidxs / nnum) - (nnum + 1) / 2
    dus = np.mod(viewidxs - 1, nnum) + 1 - (nnum + 1) / 2
    maps_x, maps_y = build_lattice_sampling_maps(centers, dvs, dus, flip_h=flip_h, flip_w=flip_w)
    views = np.empty((nnum * nnum, crop_h, crop_w), dtype=np.float32)
    for i in range(nnum * nnum):
        remapped = cv2.remap(
            raw,
            maps_x[i],
            maps_y[i],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        views[i] = remapped[:crop_h, :crop_w]
    return views


def write_summary(output_path: Path, *, args: argparse.Namespace, stats: dict[str, float], raw: np.ndarray, views: np.ndarray) -> None:
    lines = [
        "# CRA raw-mosaic simulation",
        "",
        "This run simulates a raw MLA mosaic first, then remaps it into sub-views",
        "using the same fixed-offset sampling convention as the real pipeline.",
        "",
        "The pupil is a flat-top disk with only a 1-2 px edge transition.",
        "CRA is modeled as a field-angle-linear scale and shift applied inside each MLA patch.",
        "",
        "## Parameters",
        "",
    ]
    for key, value in vars(args).items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## CRA ranges", ""])
    for key, value in stats.items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Raw", ""])
    lines.append(f"- shape: {tuple(raw.shape)}")
    lines.append(f"- dtype: {raw.dtype}")
    lines.append(f"- p1_p50_p99: {np.percentile(raw[np.isfinite(raw)], [1, 50, 99]).tolist()}")
    lines.extend(["", "## Selected remapped views", ""])
    nnum = int(args.nnum)
    selected = {
        "top_mid": nnum // 2,
        "mid_left": (nnum // 2) * nnum,
        "center": (nnum // 2) * nnum + nnum // 2,
        "mid_right": (nnum // 2) * nnum + (nnum - 1),
        "bottom_mid": (nnum - 1) * nnum + nnum // 2,
    }
    for name, idx in selected.items():
        img = views[idx]
        hp = img - cv2.GaussianBlur(img.astype(np.float32), (61, 61), 0)
        row_rms = float(np.sqrt(np.mean(hp.mean(axis=1) ** 2)))
        col_rms = float(np.sqrt(np.mean(hp.mean(axis=0) ** 2)))
        lines.append(f"### {name} view_index={idx}")
        lines.append(f"- p1_p50_p99: {np.percentile(img, [1, 50, 99]).tolist()}")
        lines.append(f"- row_profile_rms: {row_rms}")
        lines.append(f"- col_profile_rms: {col_rms}")
        lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--grid-h", type=int, default=256)
    parser.add_argument("--grid-w", type=int, default=320)
    parser.add_argument("--patch-size", type=int, default=9)
    parser.add_argument("--nnum", type=int, default=9)
    parser.add_argument("--crop-h", type=int, default=256)
    parser.add_argument("--crop-w", type=int, default=320)
    parser.add_argument("--pupil-radius-px", type=float, default=3.65)
    parser.add_argument("--edge-width-px", type=float, default=1.5)
    parser.add_argument("--cra-scale-strength", type=float, default=0.16)
    parser.add_argument("--cra-shift-strength-px", type=float, default=0.65)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw, centers, stats = simulate_raw_mosaic(
        grid_h=args.grid_h,
        grid_w=args.grid_w,
        patch_size=args.patch_size,
        pupil_radius_px=args.pupil_radius_px,
        edge_width_px=args.edge_width_px,
        cra_scale_strength=args.cra_scale_strength,
        cra_shift_strength_px=args.cra_shift_strength_px,
    )
    tifffile.imwrite(output_dir / "raw.tif", raw.astype(np.float32), imagej=True, metadata={"axes": "YX"})
    views = remap_views(
        raw,
        centers,
        nnum=args.nnum,
        crop_h=args.crop_h,
        crop_w=args.crop_w,
        flip_h=True,
        flip_w=True,
    )
    tifffile.imwrite(output_dir / "views.tif", views.astype(np.float32), imagej=True, metadata={"axes": "ZYX"})
    write_contact_sheet(views, nnum=args.nnum, output_path=output_dir / "preview.png", common_scale=True)
    write_summary(output_dir / "summary.md", args=args, stats=stats, raw=raw, views=views)
    print(output_dir)


if __name__ == "__main__":
    main()
