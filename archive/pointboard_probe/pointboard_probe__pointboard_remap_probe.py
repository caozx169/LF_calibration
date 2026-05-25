from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tifffile as tif

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROBE_DIR = Path(__file__).resolve().parent
if str(PROBE_DIR) not in sys.path:
    sys.path.insert(0, str(PROBE_DIR))

from algorithms.preprocess.no_scan_preprocess import NoScanPreprocessorV2, process_mpdat
from pointboard_detection_probe import choose_points, fit_grid
from project_contracts import load_config, raw_asset_paths, resolve_viewidxs


@dataclass
class ViewDetection:
    folder: str
    bmp_name: str
    mpdat_exists: bool
    stack_path: str
    viewidx_zero_based: int
    stack_index_zero_based: int
    uv_zero_based: tuple[int, int]
    method: str
    detected_points: int
    estimated_rows: int
    estimated_cols: int
    grid_occupancy: float
    spacing_px: float
    grid_rms_px: float
    grid_max_px: float
    orientation_angle_deg: float
    overlay_path: str
    warning: str


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Remap point-board data into view images, then probe dot detection.")
    parser.add_argument("--config", default="configs.dataset_20251222")
    parser.add_argument("--input-root", type=Path, default=Path(r"E:\rawdata\20251222\pointboard"))
    parser.add_argument("--output-root", type=Path, default=Path(r"debug\pointboard_probe"))
    parser.add_argument("--sample-names", nargs="*", default=None)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--views", choices=["center", "center5x5"], default="center")
    parser.add_argument("--force-remap", action="store_true")
    return parser


def make_preprocessor(config: dict[str, Any]) -> tuple[NoScanPreprocessorV2, list[int]]:
    raw_assets = raw_asset_paths(config)
    preprocess_cfg = config["preprocess"]
    checkerboard_cfg = config["checkerboard"]
    viewidxs = resolve_viewidxs(checkerboard_cfg["view_spec"], preprocess_cfg["Nnum"])
    white_viewidxs = resolve_viewidxs(preprocess_cfg["white_view_spec"], preprocess_cfg["Nnum"])
    preprocessor = NoScanPreprocessorV2(
        slope_map_path=raw_assets["slope_map"],
        error_map_path=raw_assets["full_img_mask"],
        centers_npy_path=raw_assets["mla_centers_ideal"],
        Nnum=preprocess_cfg["Nnum"],
        viewidxs=viewidxs,
        white_viewidxs=white_viewidxs,
        crop_h=preprocess_cfg["crop_h"],
        crop_w=preprocess_cfg["crop_w"],
        flip_h=preprocess_cfg["flip_h"],
        flip_w=preprocess_cfg["flip_w"],
        overexposed_grid_size=preprocess_cfg["overexposed_grid_size"],
        white_percentile=preprocess_cfg["white_percentile"],
        white_core_radius=preprocess_cfg["white_core_radius"],
        white_patch_radius=preprocess_cfg["white_patch_radius"],
        white_relative_floor=preprocess_cfg["white_relative_floor"],
        min_valid_weight=preprocess_cfg["min_valid_weight"],
        output_scale=preprocess_cfg["output_scale"],
        output_dtype=preprocess_cfg["output_dtype"],
        highlight_saturation_threshold=preprocess_cfg["highlight_saturation_threshold"],
        highlight_min_area=preprocess_cfg["highlight_min_area"],
        highlight_target_percentile=preprocess_cfg["highlight_target_percentile"],
        highlight_inner_feather_px=preprocess_cfg["highlight_inner_feather_px"],
        highlight_pad=preprocess_cfg["highlight_pad"],
        nan_fill_iterations=preprocess_cfg["nan_fill_iterations"],
    )
    return preprocessor, viewidxs


def iter_folders(input_root: Path, sample_names: list[str] | None, max_samples: int) -> list[Path]:
    if sample_names:
        folders = [input_root / name for name in sample_names]
    else:
        folders = sorted([path for path in input_root.iterdir() if path.is_dir()])
    if max_samples > 0:
        folders = folders[:max_samples]
    return folders


def remap_folder(
    folder: Path,
    output_root: Path,
    preprocessor: NoScanPreprocessorV2,
    postfix: str,
    force_remap: bool,
) -> tuple[Path, str, bool]:
    remap_dir = output_root / "remap"
    remap_dir.mkdir(parents=True, exist_ok=True)
    stack_path = remap_dir / f"{folder.name}.tif"
    bmp_paths = sorted([path for path in folder.iterdir() if path.suffix.lower() == postfix.lower()])
    if not bmp_paths:
        raise FileNotFoundError(f"No {postfix} file found under {folder}")
    mpdat_paths = sorted(folder.glob("*.mpdat"))
    if force_remap or not stack_path.exists():
        stack = preprocessor.process(folder, postfix=postfix)
        tif.imwrite(stack_path, stack)
        if mpdat_paths:
            img, depth, x, y = process_mpdat(mpdat_paths[0])
            tif.imwrite(remap_dir / f"{folder.name}_x.tif", x)
            tif.imwrite(remap_dir / f"{folder.name}_y.tif", y)
            tif.imwrite(remap_dir / f"{folder.name}_z.tif", depth)
            cv2.imwrite(str(remap_dir / f"{folder.name}.png"), img)
    return stack_path, bmp_paths[0].name, bool(mpdat_paths)


def to_uint8_image(view: np.ndarray) -> np.ndarray:
    arr = np.asarray(view)
    if arr.dtype == np.uint8:
        return arr
    arr = arr.astype(np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    lo, hi = np.percentile(finite, [1, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return (scaled * 255.0).astype(np.uint8)


def draw_view_overlay(view_u8: np.ndarray, points: np.ndarray, row_col: np.ndarray, output_path: Path, title: str) -> None:
    image = cv2.cvtColor(view_u8, cv2.COLOR_GRAY2BGR)
    for idx, point in enumerate(points):
        x = int(round(float(point[0])))
        y = int(round(float(point[1])))
        cv2.circle(image, (x, y), 4, (0, 255, 0), 1, lineType=cv2.LINE_AA)
        if idx < 160:
            label = f"{int(row_col[idx, 0])},{int(row_col[idx, 1])}" if len(row_col) == len(points) else str(idx)
            cv2.putText(image, label, (x + 4, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(image, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 0, 0), 2, cv2.LINE_AA)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)


def selected_stack_indices(mode: str, viewidxs: list[int], nnum: int) -> list[int]:
    center_viewidx = (nnum // 2) * nnum + nnum // 2
    if mode == "center":
        return [viewidxs.index(center_viewidx)]
    center5 = set(resolve_viewidxs("center5x5", nnum))
    return [idx for idx, viewidx in enumerate(viewidxs) if viewidx in center5]


def detect_view(
    folder: Path,
    bmp_name: str,
    mpdat_exists: bool,
    stack_path: Path,
    stack_index: int,
    viewidx: int,
    view: np.ndarray,
    nnum: int,
    output_root: Path,
) -> ViewDetection:
    view_u8 = to_uint8_image(view)
    method, points = choose_points(view_u8)
    points_fit, row_col, _residual, spacing, rms, max_res, angle, rows, cols, occupancy = fit_grid(points)
    warning = ""
    if len(points_fit) < 12:
        warning = "too_few_points"
    elif occupancy < 0.25:
        warning = "low_grid_occupancy"
    elif np.isfinite(rms) and np.isfinite(spacing) and rms > spacing * 0.25:
        warning = "high_grid_residual"
    v, u = divmod(viewidx, nnum)
    overlay_path = output_root / "remap_overlays" / f"{folder.name}_view{viewidx:02d}_{method}.png"
    draw_view_overlay(
        view_u8,
        points_fit,
        row_col,
        overlay_path,
        f"{folder.name} view={viewidx} {method} n={len(points_fit)} rms={rms:.2f}",
    )
    return ViewDetection(
        folder=folder.name,
        bmp_name=bmp_name,
        mpdat_exists=mpdat_exists,
        stack_path=str(stack_path),
        viewidx_zero_based=int(viewidx),
        stack_index_zero_based=int(stack_index),
        uv_zero_based=(int(v), int(u)),
        method=method,
        detected_points=int(len(points_fit)),
        estimated_rows=int(rows),
        estimated_cols=int(cols),
        grid_occupancy=float(occupancy),
        spacing_px=float(spacing) if np.isfinite(spacing) else float("nan"),
        grid_rms_px=float(rms) if np.isfinite(rms) else float("nan"),
        grid_max_px=float(max_res) if np.isfinite(max_res) else float("nan"),
        orientation_angle_deg=float(angle),
        overlay_path=str(overlay_path),
        warning=warning,
    )


def write_results(results: list[ViewDetection], output_root: Path, stem: str) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    payload = [asdict(result) for result in results]
    (output_root / f"{stem}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    csv_path = output_root / f"{stem}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        if not payload:
            return
        writer = csv.DictWriter(handle, fieldnames=list(payload[0].keys()))
        writer.writeheader()
        writer.writerows(payload)


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    preprocessor, viewidxs = make_preprocessor(config)
    preprocess_cfg = config["preprocess"]
    nnum = int(preprocess_cfg["Nnum"])
    stack_indices = selected_stack_indices(args.views, viewidxs, nnum)
    folders = iter_folders(args.input_root, args.sample_names, args.max_samples)
    results: list[ViewDetection] = []
    for folder in folders:
        stack_path, bmp_name, mpdat_exists = remap_folder(
            folder=folder,
            output_root=args.output_root,
            preprocessor=preprocessor,
            postfix=preprocess_cfg["input_postfix"],
            force_remap=args.force_remap,
        )
        stack = tif.imread(stack_path)
        for stack_index in stack_indices:
            viewidx = viewidxs[stack_index]
            result = detect_view(
                folder=folder,
                bmp_name=bmp_name,
                mpdat_exists=mpdat_exists,
                stack_path=stack_path,
                stack_index=stack_index,
                viewidx=viewidx,
                view=stack[stack_index],
                nnum=nnum,
                output_root=args.output_root,
            )
            results.append(result)
            print(
                f"{result.folder} view={result.viewidx_zero_based}: method={result.method} "
                f"points={result.detected_points} grid={result.estimated_rows}x{result.estimated_cols} "
                f"occupancy={result.grid_occupancy:.3f} rms={result.grid_rms_px:.2f} warning={result.warning}"
            )
    sample_part = "selected" if args.sample_names else "all"
    write_results(results, args.output_root, f"pointboard_remap_detection_{args.views}_{sample_part}")


if __name__ == "__main__":
    main()
