from __future__ import annotations

import argparse
import csv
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

from pointboard_disparity_validation import detect_view_points, to_uint8_image
from project_contracts import load_config, resolve_viewidxs


@dataclass
class MatchSummary:
    folder: str
    target_viewidx: int
    center_points: int
    target_points: int
    matched_points: int
    median_distance_px: float
    p90_distance_px: float
    max_distance_px: float
    overlay_path: str


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize independent point detections and nearest-neighbor matches.")
    parser.add_argument("--config", default="configs.dataset_20251222")
    parser.add_argument("--probe-root", type=Path, default=Path(r"debug\pointboard_probe"))
    parser.add_argument("--sample-names", nargs="*", default=["00002", "00020", "00038"])
    parser.add_argument(
        "--target-views",
        nargs="*",
        type=int,
        default=[31, 39, 41, 49],
        help="0-based viewidxs to match against center view 40.",
    )
    parser.add_argument("--max-distance", type=float, default=20.0)
    parser.add_argument("--max-lines", type=int, default=220)
    parser.add_argument("--crop-board", action="store_true", help="Also write a cropped overlay around matched points.")
    return parser


def nearest_neighbor_matches(reference: np.ndarray, target: np.ndarray, max_distance: float) -> tuple[np.ndarray, np.ndarray]:
    matches: list[tuple[int, int, float]] = []
    if len(reference) == 0 or len(target) == 0:
        return np.zeros((0, 2), dtype=np.int32), np.zeros((0,), dtype=np.float32)
    used: set[int] = set()
    for ref_idx, ref_point in enumerate(reference):
        deltas = target - ref_point[None, :]
        dists = np.sqrt(np.sum(deltas * deltas, axis=1))
        order = np.argsort(dists)
        for tgt_idx in order:
            if float(dists[tgt_idx]) > max_distance:
                break
            if int(tgt_idx) in used:
                continue
            matches.append((ref_idx, int(tgt_idx), float(dists[tgt_idx])))
            used.add(int(tgt_idx))
            break
    if not matches:
        return np.zeros((0, 2), dtype=np.int32), np.zeros((0,), dtype=np.float32)
    pairs = np.asarray([[m[0], m[1]] for m in matches], dtype=np.int32)
    distances = np.asarray([m[2] for m in matches], dtype=np.float32)
    return pairs, distances


def make_overlay(
    center_view: np.ndarray,
    target_view: np.ndarray,
    center_points: np.ndarray,
    target_points: np.ndarray,
    pairs: np.ndarray,
    distances: np.ndarray,
    output_path: Path,
    title: str,
    max_lines: int,
) -> None:
    center_u8 = to_uint8_image(center_view)
    target_u8 = to_uint8_image(target_view)
    image = cv2.cvtColor(cv2.addWeighted(center_u8, 0.55, target_u8, 0.45, 0), cv2.COLOR_GRAY2BGR)

    for point in center_points:
        cv2.circle(image, (int(round(point[0])), int(round(point[1]))), 3, (0, 255, 0), 1, lineType=cv2.LINE_AA)
    for point in target_points:
        cv2.circle(image, (int(round(point[0])), int(round(point[1]))), 3, (255, 0, 0), 1, lineType=cv2.LINE_AA)

    if len(pairs) > max_lines:
        order = np.argsort(distances)[:max_lines]
    else:
        order = np.arange(len(pairs))
    for idx in order:
        ref_idx, tgt_idx = pairs[idx]
        p0 = center_points[ref_idx]
        p1 = target_points[tgt_idx]
        dist = float(distances[idx])
        color = (0, 220, 255) if dist < 8 else (0, 128, 255)
        cv2.line(
            image,
            (int(round(p0[0])), int(round(p0[1]))),
            (int(round(p1[0])), int(round(p1[1]))),
            color,
            1,
            lineType=cv2.LINE_AA,
        )
    cv2.putText(image, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(image, "green=center, blue=target, yellow/orange=NN match", (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)


def write_cropped_overlay(full_overlay_path: Path, center_points: np.ndarray, target_points: np.ndarray, margin: int = 80) -> Path:
    image = cv2.imread(str(full_overlay_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to read overlay: {full_overlay_path}")
    all_points = np.vstack([center_points, target_points])
    finite = all_points[np.all(np.isfinite(all_points), axis=1)]
    if len(finite) == 0:
        return full_overlay_path
    h, w = image.shape[:2]
    x0 = max(0, int(np.floor(np.min(finite[:, 0]))) - margin)
    y0 = max(0, int(np.floor(np.min(finite[:, 1]))) - margin)
    x1 = min(w, int(np.ceil(np.max(finite[:, 0]))) + margin)
    y1 = min(h, int(np.ceil(np.max(finite[:, 1]))) + margin)
    cropped_path = full_overlay_path.with_name(full_overlay_path.stem + "_crop.png")
    cv2.imwrite(str(cropped_path), image[y0:y1, x0:x1])
    return cropped_path


def process_sample(
    folder: str,
    config: dict[str, Any],
    probe_root: Path,
    target_views: list[int],
    max_distance: float,
    max_lines: int,
    crop_board: bool,
) -> list[MatchSummary]:
    remap_dir = probe_root / "remap"
    stack_path = remap_dir / f"{folder}.tif"
    stack = tif.imread(stack_path)
    nnum = int(config["preprocess"]["Nnum"])
    viewidxs = resolve_viewidxs(config["checkerboard"]["view_spec"], nnum)
    center_viewidx = (nnum // 2) * nnum + nnum // 2
    center_stack_idx = viewidxs.index(center_viewidx)
    center_points, _row_col, _rms, _spacing = detect_view_points(stack[center_stack_idx])
    results: list[MatchSummary] = []
    for target_viewidx in target_views:
        target_stack_idx = viewidxs.index(target_viewidx)
        target_points, _row_col, _rms, _spacing = detect_view_points(stack[target_stack_idx])
        pairs, distances = nearest_neighbor_matches(center_points, target_points, max_distance=max_distance)
        output_path = probe_root / "nn_match_overlays" / f"{folder}_center40_to_view{target_viewidx:02d}.png"
        title = (
            f"{folder}: center40 -> view{target_viewidx}, "
            f"matches={len(pairs)}, med={np.median(distances) if len(distances) else np.nan:.2f}px"
        )
        make_overlay(
            stack[center_stack_idx],
            stack[target_stack_idx],
            center_points,
            target_points,
            pairs,
            distances,
            output_path,
            title,
            max_lines=max_lines,
        )
        if crop_board:
            write_cropped_overlay(output_path, center_points[pairs[:, 0]] if len(pairs) else center_points, target_points[pairs[:, 1]] if len(pairs) else target_points)
        results.append(
            MatchSummary(
                folder=folder,
                target_viewidx=int(target_viewidx),
                center_points=int(len(center_points)),
                target_points=int(len(target_points)),
                matched_points=int(len(pairs)),
                median_distance_px=float(np.median(distances)) if len(distances) else float("nan"),
                p90_distance_px=float(np.percentile(distances, 90)) if len(distances) else float("nan"),
                max_distance_px=float(np.max(distances)) if len(distances) else float("nan"),
                overlay_path=str(output_path),
            )
        )
    return results


def write_summary(results: list[MatchSummary], probe_root: Path) -> None:
    output_path = probe_root / "nn_match_overlays" / "nn_match_summary.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(result) for result in results]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        if not payload:
            return
        writer = csv.DictWriter(handle, fieldnames=list(payload[0].keys()))
        writer.writeheader()
        writer.writerows(payload)


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    all_results: list[MatchSummary] = []
    for folder in args.sample_names:
        results = process_sample(
            folder=folder,
            config=config,
            probe_root=args.probe_root,
            target_views=args.target_views,
            max_distance=args.max_distance,
            max_lines=args.max_lines,
            crop_board=args.crop_board,
        )
        all_results.extend(results)
        for result in results:
            print(
                f"{result.folder} view={result.target_viewidx}: "
                f"matches={result.matched_points}/{result.center_points}, "
                f"median={result.median_distance_px:.2f}, p90={result.p90_distance_px:.2f}, "
                f"out={result.overlay_path}"
            )
    write_summary(all_results, args.probe_root)


if __name__ == "__main__":
    main()
