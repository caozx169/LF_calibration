from __future__ import annotations

from configs.contracts import SCRATCH_ROOT

import argparse
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tifffile
import torch
from PIL import Image
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_ROOT = SCRATCH_ROOT / "semantic_mask_pilot"
DEFAULT_REVIEW_ROOT = REPO_ROOT / "configs" / "sample_lists" / "reviews"
DEFAULT_SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
DEFAULT_SAM2_CHECKPOINT = Path(r"D:\tmp\sam2\checkpoints\sam2.1_hiera_large.pt")


@dataclass(frozen=True)
class RealSet:
    key: str
    dataset: str
    dataset_label: str
    set_name: str
    directory: Path


REAL_SETS = {
    "1031_real1": RealSet(
        key="1031_real1",
        dataset="20251031",
        dataset_label="1031",
        set_name="real1",
        directory=Path(r"D:\BBNC\Dataset\20251031\noscan3\real_remap"),
    ),
    "1109_real2": RealSet(
        key="1109_real2",
        dataset="20251031",
        dataset_label="1109",
        set_name="real2",
        directory=Path(r"D:\BBNC\Dataset\20251031\noscan3\real2_remap"),
    ),
    "1222_real1": RealSet(
        key="1222_real1",
        dataset="20251222",
        dataset_label="1222",
        set_name="real1",
        directory=Path(r"D:\BBNC\Dataset\20251222\real_remap"),
    ),
    "0524_real1": RealSet(
        key="0524_real1",
        dataset="20260524",
        dataset_label="0524",
        set_name="real1",
        directory=Path(r"D:\BBNC\Dataset\20260524\real_remap"),
    ),
    "0526_real1": RealSet(
        key="0526_real1",
        dataset="20260526",
        dataset_label="0526",
        set_name="real1",
        directory=Path(r"D:\BBNC\Dataset\20260526\real_remap"),
    ),
    "0526_2_real1": RealSet(
        key="0526_2_real1",
        dataset="20260526_2",
        dataset_label="0526_2",
        set_name="real1",
        directory=Path(r"D:\BBNC\Dataset\20260526_2\real_remap"),
    ),
}


LABELS = {
    0: {"name": "background", "color": (0, 0, 0)},
    1: {"name": "floor_or_tabletop", "color": (40, 190, 70)},
    2: {"name": "foreground_object", "color": (230, 60, 40)},
    255: {"name": "uncertain", "color": (40, 90, 240)},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Small AGY + SAM2 semantic-mask pilot for real-scene center views."
    )
    parser.add_argument(
        "--sample",
        action="append",
        default=[],
        help="Sample spec as key:sample_id or key/sample_id, e.g. 1222_real1:00022.",
    )
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--review-root", type=Path, default=DEFAULT_REVIEW_ROOT)
    parser.add_argument("--center-frame-index", type=int, default=40)
    parser.add_argument("--sam2-config", default=DEFAULT_SAM2_CONFIG)
    parser.add_argument("--sam2-checkpoint", type=Path, default=DEFAULT_SAM2_CHECKPOINT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--agy-exe", default="agy")
    parser.add_argument("--agy-timeout", default="8m")
    parser.add_argument("--skip-permissions", action="store_true")
    parser.add_argument("--skip-agy-plan", action="store_true")
    parser.add_argument("--skip-agy-review", action="store_true")
    parser.add_argument("--retry-rejected", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--save-stable-review", action="store_true")
    return parser.parse_args()


def path_for_prompt(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/")


def load_json_or_none(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_sample_spec(spec: str) -> tuple[RealSet, str]:
    normalized = spec.strip().replace("/", ":")
    if ":" not in normalized:
        raise ValueError(f"sample spec must be key:sample_id, got {spec!r}")
    key, sample_id = normalized.split(":", 1)
    if key not in REAL_SETS:
        raise ValueError(f"unknown real-set key {key!r}; known: {', '.join(sorted(REAL_SETS))}")
    return REAL_SETS[key], sample_id


def tiff_for_sample(real_set: RealSet, sample_id: str) -> Path:
    path = real_set.directory / f"{sample_id}_interp.tif"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def extract_center_png(tiff_path: Path, png_path: Path, frame_index: int, force: bool) -> np.ndarray:
    if png_path.exists() and not force:
        gray = np.asarray(Image.open(png_path).convert("L"))
        return gray

    arr = tifffile.imread(tiff_path)
    if arr.ndim == 2:
        frame = arr
    elif arr.ndim == 3:
        idx = min(max(frame_index, 0), arr.shape[0] - 1)
        frame = arr[idx]
    else:
        raise ValueError(f"unexpected TIFF shape for {tiff_path}: {arr.shape}")

    f = frame.astype(np.float32)
    finite = np.isfinite(f)
    if not np.any(finite):
        gray = np.zeros(f.shape, dtype=np.uint8)
    else:
        lo, hi = np.percentile(f[finite], [1, 99])
        if hi <= lo:
            gray = np.zeros(f.shape, dtype=np.uint8)
        else:
            gray = np.clip((f - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)

    png_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(gray, mode="L").save(png_path)
    return gray


def build_prompt_plan_prompt(
    real_set: RealSet,
    sample_id: str,
    center_png: Path,
    source_tiff: Path,
    output_json: Path,
) -> str:
    image_path = path_for_prompt(center_png)
    source_path = path_for_prompt(source_tiff)
    output_path = path_for_prompt(output_json)
    return f"""You are a visual prompt planner for a coarse semantic segmentation pilot.

Inspect this local center-view PNG:
{image_path}

Source TIFF stack:
{source_path}

Write exactly one strict JSON file to:
{output_path}

Do not write Markdown. Do not modify any other file.

Goal:
- Produce controlled SAM prompt hints for only these coarse labels:
  - foreground_object
  - floor_or_tabletop
  - background
- The masks only need to separate foreground objects from floor/table/large support surface and remaining background.
- This pilot uses SAM2 point/box prompts, not text prompts. Text prompts are kept for future SAM3/GroundingDINO use.

Coordinate rules:
- All coordinates must be normalized floats in [0, 1].
- boxes_norm are [x0, y0, x1, y1].
- positive_points_norm and negative_points_norm are [x, y].
- Prefer one or two foreground boxes around the main visible objects.
- For floor_or_tabletop, use positive points on the support plane, not on objects.
- For background, use positive points on wall/far background if visible.
- Leave arrays empty when uncertain.

Context:
- dataset: {real_set.dataset}
- dataset_label: {real_set.dataset_label}
- set: {real_set.set_name}
- sample_id: {sample_id}

Output schema:
{{
  "schema_version": "semantic_mask_prompt_plan.v1",
  "dataset": "{real_set.dataset}",
  "dataset_label": "{real_set.dataset_label}",
  "set": "{real_set.set_name}",
  "sample_key": "{real_set.key}",
  "sample_id": "{sample_id}",
  "image_path": "{image_path}",
  "source_image_path": "{source_path}",
  "can_view_image": true,
  "scene_type": "tabletop|floor|mixed|unknown",
  "targets": [
    {{
      "label": "foreground_object",
      "text_prompts": [],
      "boxes_norm": [],
      "positive_points_norm": [],
      "negative_points_norm": [],
      "notes": ""
    }},
    {{
      "label": "floor_or_tabletop",
      "text_prompts": [],
      "boxes_norm": [],
      "positive_points_norm": [],
      "negative_points_norm": [],
      "notes": ""
    }},
    {{
      "label": "background",
      "text_prompts": [],
      "boxes_norm": [],
      "positive_points_norm": [],
      "negative_points_norm": [],
      "notes": ""
    }}
  ],
  "uncertain_regions_norm": [],
  "confidence": 0.0,
  "notes": ""
}}
"""


def build_review_prompt(
    real_set: RealSet,
    sample_id: str,
    center_png: Path,
    overlay_png: Path,
    semantic_png: Path,
    plan_json: Path,
    output_json: Path,
) -> str:
    return f"""You are a visual QA reviewer for a coarse semantic-mask pilot.

Inspect these local images:
- center view: {path_for_prompt(center_png)}
- mask overlay: {path_for_prompt(overlay_png)}
- raw semantic mask PNG: {path_for_prompt(semantic_png)}

Prompt plan JSON used by the mask generator:
{path_for_prompt(plan_json)}

Write exactly one strict JSON file to:
{path_for_prompt(output_json)}

Do not write Markdown. Do not modify any other file.

Label colors in overlay:
- red: foreground_object
- green: floor_or_tabletop
- blue: uncertain
- uncolored/dark: background

Review goal:
- Decide whether the coarse mask is good enough to separate foreground object, floor/table/support surface, and background.
- It is okay if object boundaries are not perfect.
- Fail if the foreground is mostly missing, the support surface is mostly wrong, or large background is mislabeled as foreground.

Output schema:
{{
  "schema_version": "semantic_mask_agy_review.v1",
  "dataset": "{real_set.dataset}",
  "dataset_label": "{real_set.dataset_label}",
  "set": "{real_set.set_name}",
  "sample_key": "{real_set.key}",
  "sample_id": "{sample_id}",
  "center_image_path": "{path_for_prompt(center_png)}",
  "overlay_image_path": "{path_for_prompt(overlay_png)}",
  "semantic_mask_path": "{path_for_prompt(semantic_png)}",
  "can_view_overlay": true,
  "verdict": "pass|needs_retry|reject",
  "foreground_quality": "good|partial|bad|unknown",
  "surface_quality": "good|partial|bad|unknown",
  "background_quality": "good|partial|bad|unknown",
  "major_errors": [],
  "retry_hints": {{
    "foreground_positive_points_norm": [],
    "foreground_boxes_norm": [],
    "surface_positive_points_norm": [],
    "background_positive_points_norm": []
  }},
  "confidence": 0.0,
  "notes": ""
}}
"""


def run_agy(agy_exe: str, prompt: str, timeout: str, skip_permissions: bool) -> int:
    args = [agy_exe]
    if skip_permissions:
        args.append("--dangerously-skip-permissions")
    args.extend(["--print", prompt, "--print-timeout", timeout])

    repo_cache = REPO_ROOT / "cache"
    repo_cache_existed = repo_cache.exists()
    result = subprocess.run(args, cwd=REPO_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not repo_cache_existed and repo_cache.exists():
        cache_files = list(repo_cache.rglob("*"))
        if len(cache_files) == 1 and cache_files[0].name == "projects.json":
            cache_files[0].unlink(missing_ok=True)
            repo_cache.rmdir()
    return result.returncode


def fallback_plan(real_set: RealSet, sample_id: str, center_png: Path, source_tiff: Path) -> dict[str, Any]:
    return {
        "schema_version": "semantic_mask_prompt_plan.v1",
        "dataset": real_set.dataset,
        "dataset_label": real_set.dataset_label,
        "set": real_set.set_name,
        "sample_key": real_set.key,
        "sample_id": sample_id,
        "image_path": path_for_prompt(center_png),
        "source_image_path": path_for_prompt(source_tiff),
        "can_view_image": False,
        "scene_type": "unknown",
        "targets": [
            {
                "label": "foreground_object",
                "text_prompts": ["foreground object", "object on support surface"],
                "boxes_norm": [[0.18, 0.12, 0.82, 0.82]],
                "positive_points_norm": [[0.50, 0.50]],
                "negative_points_norm": [[0.08, 0.08], [0.92, 0.92]],
                "notes": "fallback center object prompt",
            },
            {
                "label": "floor_or_tabletop",
                "text_prompts": ["tabletop", "floor", "support surface"],
                "boxes_norm": [],
                "positive_points_norm": [[0.50, 0.86], [0.25, 0.78], [0.75, 0.78]],
                "negative_points_norm": [[0.50, 0.50]],
                "notes": "fallback lower support-surface prompt",
            },
            {
                "label": "background",
                "text_prompts": ["background", "wall"],
                "boxes_norm": [],
                "positive_points_norm": [[0.50, 0.08], [0.12, 0.12], [0.88, 0.12]],
                "negative_points_norm": [[0.50, 0.50]],
                "notes": "fallback upper background prompt",
            },
        ],
        "uncertain_regions_norm": [],
        "confidence": 0.0,
        "notes": "generated locally because AGY prompt plan was unavailable or invalid",
    }


def retry_plan_from_review(
    base_plan: dict[str, Any],
    review: dict[str, Any],
    real_set: RealSet,
    sample_id: str,
    center_png: Path,
    source_tiff: Path,
) -> dict[str, Any]:
    hints = review.get("retry_hints") or {}
    fg_points = hints.get("foreground_positive_points_norm") or []
    fg_boxes = hints.get("foreground_boxes_norm") or []
    surface_points = hints.get("surface_positive_points_norm") or []
    bg_points = hints.get("background_positive_points_norm") or []

    base_targets = normalize_targets(base_plan)
    base_fg = base_targets.get("foreground_object", {})
    base_surface = base_targets.get("floor_or_tabletop", {})
    base_bg = base_targets.get("background", {})

    fg_points = fg_points or base_fg.get("positive_points_norm", [])
    fg_boxes = fg_boxes or base_fg.get("boxes_norm", [])
    surface_points = surface_points or base_surface.get("positive_points_norm", [])
    bg_points = bg_points or base_bg.get("positive_points_norm", [])

    return {
        "schema_version": "semantic_mask_prompt_plan.v1",
        "dataset": real_set.dataset,
        "dataset_label": real_set.dataset_label,
        "set": real_set.set_name,
        "sample_key": real_set.key,
        "sample_id": sample_id,
        "image_path": path_for_prompt(center_png),
        "source_image_path": path_for_prompt(source_tiff),
        "can_view_image": True,
        "scene_type": base_plan.get("scene_type", "unknown"),
        "targets": [
            {
                "label": "foreground_object",
                "text_prompts": base_fg.get("text_prompts", ["foreground object"]),
                "boxes_norm": fg_boxes,
                "positive_points_norm": fg_points,
                "negative_points_norm": bg_points + surface_points,
                "notes": "retry from AGY review hints; background and surface hints used as negatives",
            },
            {
                "label": "floor_or_tabletop",
                "text_prompts": base_surface.get("text_prompts", ["floor", "tabletop", "support surface"]),
                "boxes_norm": [],
                "positive_points_norm": surface_points,
                "negative_points_norm": fg_points + bg_points,
                "notes": "retry from AGY review hints; foreground and background hints used as negatives",
            },
            {
                "label": "background",
                "text_prompts": base_bg.get("text_prompts", ["background", "wall"]),
                "boxes_norm": [],
                "positive_points_norm": bg_points,
                "negative_points_norm": fg_points + surface_points,
                "notes": "retry from AGY review hints; foreground and surface hints used as negatives",
            },
        ],
        "uncertain_regions_norm": [],
        "confidence": review.get("confidence", 0.0),
        "notes": "retry_1 plan built from AGY review retry_hints",
    }


def clamp_point(point: Any, width: int, height: int) -> list[float] | None:
    if not isinstance(point, list | tuple) or len(point) != 2:
        return None
    try:
        x = float(point[0])
        y = float(point[1])
    except (TypeError, ValueError):
        return None
    if not np.isfinite(x) or not np.isfinite(y):
        return None
    x = float(np.clip(x, 0.0, 1.0) * (width - 1))
    y = float(np.clip(y, 0.0, 1.0) * (height - 1))
    return [x, y]


def clamp_box(box: Any, width: int, height: int) -> list[float] | None:
    if not isinstance(box, list | tuple) or len(box) != 4:
        return None
    try:
        x0, y0, x1, y1 = [float(v) for v in box]
    except (TypeError, ValueError):
        return None
    if not all(np.isfinite(v) for v in [x0, y0, x1, y1]):
        return None
    x0, x1 = sorted([float(np.clip(x0, 0.0, 1.0)), float(np.clip(x1, 0.0, 1.0))])
    y0, y1 = sorted([float(np.clip(y0, 0.0, 1.0)), float(np.clip(y1, 0.0, 1.0))])
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0 * (width - 1), y0 * (height - 1), x1 * (width - 1), y1 * (height - 1)]


def normalize_targets(plan: dict[str, Any]) -> dict[str, dict[str, Any]]:
    targets: dict[str, dict[str, Any]] = {}
    for target in plan.get("targets", []):
        if isinstance(target, dict) and isinstance(target.get("label"), str):
            targets[target["label"]] = target
    return targets


def predict_target_mask(
    predictor: SAM2ImagePredictor,
    target: dict[str, Any],
    width: int,
    height: int,
) -> np.ndarray:
    combined = np.zeros((height, width), dtype=bool)
    positives = [
        p for p in (clamp_point(p, width, height) for p in target.get("positive_points_norm", [])) if p
    ]
    negatives = [
        p for p in (clamp_point(p, width, height) for p in target.get("negative_points_norm", [])) if p
    ]
    boxes = [b for b in (clamp_box(b, width, height) for b in target.get("boxes_norm", [])) if b]

    def add_prediction(points: list[list[float]], labels: list[int], box: list[float] | None) -> None:
        nonlocal combined
        point_coords = np.asarray(points, dtype=np.float32) if points else None
        point_labels = np.asarray(labels, dtype=np.int32) if labels else None
        box_arr = np.asarray(box, dtype=np.float32) if box is not None else None
        masks, scores, _ = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=box_arr,
            multimask_output=True,
            return_logits=False,
        )
        if len(masks) == 0:
            return
        best_idx = int(np.argmax(scores))
        combined |= masks[best_idx].astype(bool)

    if boxes:
        for box in boxes:
            points = positives + negatives
            labels = [1] * len(positives) + [0] * len(negatives)
            add_prediction(points, labels, box)
    elif positives:
        points = positives + negatives
        labels = [1] * len(positives) + [0] * len(negatives)
        add_prediction(points, labels, None)

    return clean_mask(combined)


def clean_mask(mask: np.ndarray) -> np.ndarray:
    if not np.any(mask):
        return mask
    mask_u8 = mask.astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask_u8 > 0


def make_semantic_mask(
    predictor: SAM2ImagePredictor,
    image_rgb: np.ndarray,
    plan: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    height, width = image_rgb.shape[:2]
    targets = normalize_targets(plan)
    masks: dict[str, np.ndarray] = {}
    for label in ["background", "floor_or_tabletop", "foreground_object"]:
        target = targets.get(label, {})
        masks[label] = predict_target_mask(predictor, target, width, height)

    semantic = np.zeros((height, width), dtype=np.uint8)
    semantic[masks["floor_or_tabletop"]] = 1
    semantic[masks["foreground_object"]] = 2
    overlap = masks["foreground_object"] & masks["floor_or_tabletop"]
    semantic[overlap] = 255
    semantic[masks["background"] & (semantic == 0)] = 0

    stats: dict[str, Any] = {
        "shape": [int(height), int(width)],
        "counts": {LABELS[int(k)]["name"]: int(np.sum(semantic == k)) for k in [0, 1, 2, 255]},
        "fractions": {
            LABELS[int(k)]["name"]: float(np.mean(semantic == k)) for k in [0, 1, 2, 255]
        },
    }
    return semantic, stats


def save_mask_outputs(sample_dir: Path, center_gray: np.ndarray, semantic: np.ndarray) -> dict[str, Path]:
    center_rgb = np.repeat(center_gray[:, :, None], 3, axis=2)
    overlay = center_rgb.astype(np.float32)
    alpha = 0.46
    for label_id in [1, 2, 255]:
        mask = semantic == label_id
        color = np.asarray(LABELS[label_id]["color"], dtype=np.float32)
        overlay[mask] = overlay[mask] * (1.0 - alpha) + color * alpha
    overlay_u8 = np.clip(overlay, 0, 255).astype(np.uint8)

    paths = {
        "semantic": sample_dir / "semantic_mask.png",
        "overlay": sample_dir / "overlay.png",
    }
    Image.fromarray(semantic, mode="L").save(paths["semantic"])
    Image.fromarray(overlay_u8, mode="RGB").save(paths["overlay"])

    class_dir = sample_dir / "class_masks"
    class_dir.mkdir(parents=True, exist_ok=True)
    for label_id in [1, 2, 255]:
        label_name = LABELS[label_id]["name"]
        mask_png = ((semantic == label_id).astype(np.uint8) * 255)
        path = class_dir / f"{label_name}.png"
        Image.fromarray(mask_png, mode="L").save(path)
        paths[label_name] = path
    return paths


def run_sam2_plan(
    predictor: SAM2ImagePredictor,
    center_gray: np.ndarray,
    plan: dict[str, Any],
    output_dir: Path,
    meta_path: Path,
    meta: dict[str, Any],
) -> tuple[dict[str, Path], dict[str, Any]]:
    center_rgb = np.repeat(center_gray[:, :, None], 3, axis=2)
    predictor.set_image(center_rgb)
    semantic, stats = make_semantic_mask(predictor, center_rgb, plan)
    output_paths = save_mask_outputs(output_dir, center_gray, semantic)
    meta["semantic_mask_path"] = path_for_prompt(output_paths["semantic"])
    meta["overlay_image_path"] = path_for_prompt(output_paths["overlay"])
    meta["stats"] = stats
    write_json(meta_path, meta)
    return output_paths, stats


def write_stable_review(summary: list[dict[str, Any]], review_root: Path) -> None:
    review_root.mkdir(parents=True, exist_ok=True)
    json_path = review_root / "semantic_mask_pilot_agy_review.json"
    md_path = review_root / "semantic_mask_pilot_agy_review.md"
    payload = {
        "schema_version": "semantic_mask_pilot_summary.v1",
        "samples": summary,
    }
    write_json(json_path, payload)

    lines = [
        "# Semantic Mask Pilot AGY Review",
        "",
        "| sample | verdict | foreground | surface | background | notes |",
        "|---|---|---|---|---|---|",
    ]
    for row in summary:
        retry = row.get("retry_1") or {}
        review = retry.get("agy_review") or row.get("agy_review") or {}
        sample = f"{row['sample_key']}/{row['sample_id']}"
        verdict = review.get("verdict", row.get("review_status", "unknown"))
        fg = review.get("foreground_quality", "unknown")
        surface = review.get("surface_quality", "unknown")
        bg = review.get("background_quality", "unknown")
        notes = str(review.get("notes", row.get("notes", ""))).replace("|", "/")
        lines.append(f"| {sample} | {verdict} | {fg} | {surface} | {bg} | {notes} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    if not args.sample:
        args.sample = ["1222_real1:00022", "1031_real1:00001", "1109_real2:00027"]

    if not args.sam2_checkpoint.exists():
        raise FileNotFoundError(args.sam2_checkpoint)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    sample_specs = [parse_sample_spec(spec) for spec in args.sample]
    args.out_root.mkdir(parents=True, exist_ok=True)

    model = build_sam2(args.sam2_config, str(args.sam2_checkpoint), device=args.device)
    predictor = SAM2ImagePredictor(model)

    summary: list[dict[str, Any]] = []
    for real_set, sample_id in sample_specs:
        sample_dir = args.out_root / f"{real_set.key}__{sample_id}"
        sample_dir.mkdir(parents=True, exist_ok=True)

        source_tiff = tiff_for_sample(real_set, sample_id)
        center_png = sample_dir / "center.png"
        plan_json = sample_dir / "prompt_plan.json"
        review_json = sample_dir / "agy_review.json"
        meta_json = sample_dir / "mask_meta.json"

        print(f"[{real_set.key}/{sample_id}] extracting center view", flush=True)
        center_gray = extract_center_png(source_tiff, center_png, args.center_frame_index, args.force)
        center_rgb = np.repeat(center_gray[:, :, None], 3, axis=2)

        if (not plan_json.exists() or args.force) and not args.skip_agy_plan:
            print(f"[{real_set.key}/{sample_id}] asking AGY for prompt plan", flush=True)
            prompt = build_prompt_plan_prompt(real_set, sample_id, center_png, source_tiff, plan_json)
            exit_code = run_agy(args.agy_exe, prompt, args.agy_timeout, args.skip_permissions)
            print(f"[{real_set.key}/{sample_id}] AGY prompt-plan exit={exit_code}", flush=True)

        plan = load_json_or_none(plan_json)
        if not isinstance(plan, dict) or plan.get("schema_version") != "semantic_mask_prompt_plan.v1":
            plan = fallback_plan(real_set, sample_id, center_png, source_tiff)
            write_json(plan_json, plan)
            plan_status = "fallback"
        else:
            plan_status = "agy"

        print(f"[{real_set.key}/{sample_id}] running SAM2 prompts ({plan_status})", flush=True)
        meta = {
            "schema_version": "semantic_mask_pilot_meta.v1",
            "sample_key": real_set.key,
            "dataset": real_set.dataset,
            "dataset_label": real_set.dataset_label,
            "set": real_set.set_name,
            "sample_id": sample_id,
            "source_image_path": path_for_prompt(source_tiff),
            "center_image_path": path_for_prompt(center_png),
            "prompt_plan_path": path_for_prompt(plan_json),
            "plan_status": plan_status,
            "sam2_config": args.sam2_config,
            "sam2_checkpoint": path_for_prompt(args.sam2_checkpoint),
        }
        output_paths, stats = run_sam2_plan(predictor, center_gray, plan, sample_dir, meta_json, meta)

        review_status = "skipped"
        review: dict[str, Any] | None = None
        if not args.skip_agy_review:
            if not review_json.exists() or args.force:
                print(f"[{real_set.key}/{sample_id}] asking AGY to review overlay", flush=True)
                prompt = build_review_prompt(
                    real_set,
                    sample_id,
                    center_png,
                    output_paths["overlay"],
                    output_paths["semantic"],
                    plan_json,
                    review_json,
                )
                exit_code = run_agy(args.agy_exe, prompt, args.agy_timeout, args.skip_permissions)
                print(f"[{real_set.key}/{sample_id}] AGY review exit={exit_code}", flush=True)
            review = load_json_or_none(review_json)
            review_status = "ok" if isinstance(review, dict) else "missing_or_invalid"

        row = {
            "sample_key": real_set.key,
            "sample_id": sample_id,
            "sample_dir": path_for_prompt(sample_dir),
            "center_image_path": path_for_prompt(center_png),
            "prompt_plan_path": path_for_prompt(plan_json),
            "semantic_mask_path": path_for_prompt(output_paths["semantic"]),
            "overlay_image_path": path_for_prompt(output_paths["overlay"]),
            "mask_meta_path": path_for_prompt(meta_json),
            "agy_review_path": path_for_prompt(review_json),
            "plan_status": plan_status,
            "review_status": review_status,
            "stats": stats,
            "agy_review": review,
        }

        if args.retry_rejected and isinstance(review, dict) and review.get("verdict") != "pass":
            retry_dir = sample_dir / "retry_1"
            retry_dir.mkdir(parents=True, exist_ok=True)
            retry_plan_json = retry_dir / "prompt_plan.json"
            retry_review_json = retry_dir / "agy_review.json"
            retry_meta_json = retry_dir / "mask_meta.json"
            retry_plan = retry_plan_from_review(plan, review, real_set, sample_id, center_png, source_tiff)
            write_json(retry_plan_json, retry_plan)

            print(f"[{real_set.key}/{sample_id}] running retry_1 SAM2 prompts", flush=True)
            retry_meta = {
                "schema_version": "semantic_mask_pilot_meta.v1",
                "sample_key": real_set.key,
                "dataset": real_set.dataset,
                "dataset_label": real_set.dataset_label,
                "set": real_set.set_name,
                "sample_id": sample_id,
                "source_image_path": path_for_prompt(source_tiff),
                "center_image_path": path_for_prompt(center_png),
                "prompt_plan_path": path_for_prompt(retry_plan_json),
                "plan_status": "agy_retry_hints",
                "sam2_config": args.sam2_config,
                "sam2_checkpoint": path_for_prompt(args.sam2_checkpoint),
            }
            retry_output_paths, retry_stats = run_sam2_plan(
                predictor, center_gray, retry_plan, retry_dir, retry_meta_json, retry_meta
            )

            retry_review_status = "skipped"
            retry_review: dict[str, Any] | None = None
            if not args.skip_agy_review:
                if not retry_review_json.exists() or args.force:
                    print(f"[{real_set.key}/{sample_id}] asking AGY to review retry_1 overlay", flush=True)
                    prompt = build_review_prompt(
                        real_set,
                        sample_id,
                        center_png,
                        retry_output_paths["overlay"],
                        retry_output_paths["semantic"],
                        retry_plan_json,
                        retry_review_json,
                    )
                    exit_code = run_agy(args.agy_exe, prompt, args.agy_timeout, args.skip_permissions)
                    print(f"[{real_set.key}/{sample_id}] AGY retry_1 review exit={exit_code}", flush=True)
                retry_review = load_json_or_none(retry_review_json)
                retry_review_status = "ok" if isinstance(retry_review, dict) else "missing_or_invalid"

            row["retry_1"] = {
                "prompt_plan_path": path_for_prompt(retry_plan_json),
                "semantic_mask_path": path_for_prompt(retry_output_paths["semantic"]),
                "overlay_image_path": path_for_prompt(retry_output_paths["overlay"]),
                "mask_meta_path": path_for_prompt(retry_meta_json),
                "agy_review_path": path_for_prompt(retry_review_json),
                "review_status": retry_review_status,
                "stats": retry_stats,
                "agy_review": retry_review,
            }

        summary.append(row)

    summary_path = args.out_root / "summary.json"
    write_json(summary_path, {"schema_version": "semantic_mask_pilot_summary.v1", "samples": summary})
    if args.save_stable_review:
        write_stable_review(summary, args.review_root)
    print(f"Wrote summary: {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
