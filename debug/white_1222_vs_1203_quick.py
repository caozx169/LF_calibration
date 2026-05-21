from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms.raw_calib import ext_bad_pixels, ext_slope, mla_calibration
from project_contracts import load_config


GROUPS = {
    "20251203_sum": {
        "sum_dir": Path(r"E:\rawdata\20251203\sum"),
        "out_dir": Path(r"D:\BBNC\Dataset\white_compare\20251203_sum"),
    },
    "20251222_white": {
        "sum_dir": Path(r"E:\rawdata\20251222\white"),
        "out_dir": Path(r"D:\BBNC\Dataset\white_compare\20251222_white"),
    },
}

REPORT_PATH = Path(r"D:\BBNC\Dataset\white_compare\white_1222_vs_1203_quick.md")


def positive_slope_stats(slope: np.ndarray) -> dict[str, float]:
    """Return compact percentile statistics for positive finite slopes."""
    positive = slope[np.isfinite(slope) & (slope > 0)]
    if positive.size == 0:
        return {key: float("nan") for key in ["min", "p1", "p5", "median", "p95", "p99", "p99_95", "max"]}
    qs = np.percentile(positive, [1.0, 5.0, 50.0, 95.0, 99.0, 99.95])
    return {
        "min": float(np.min(positive)),
        "p1": float(qs[0]),
        "p5": float(qs[1]),
        "median": float(qs[2]),
        "p95": float(qs[3]),
        "p99": float(qs[4]),
        "p99_95": float(qs[5]),
        "max": float(np.max(positive)),
    }


def vector_stats(vectors: np.ndarray) -> dict[str, float]:
    """Return norm statistics for a set of 2-D vectors."""
    if vectors.size == 0:
        return {key: float("nan") for key in ["mean", "median", "p95", "max"]}
    norms = np.linalg.norm(vectors, axis=1)
    return {
        "mean": float(np.mean(norms)),
        "median": float(np.median(norms)),
        "p95": float(np.percentile(norms, 95.0)),
        "max": float(np.max(norms)),
    }


def fit_lattice_vectors(centers: np.ndarray) -> dict[str, Any]:
    """Fit affine lattice vectors in (y, x) coordinates."""
    valid = np.isfinite(centers[:, :, 0]) & np.isfinite(centers[:, :, 1])
    i_idx, j_idx = np.where(valid)
    if i_idx.size < 3:
        raise ValueError("Not enough finite centers to fit lattice vectors")
    design = np.column_stack([np.ones_like(i_idx), j_idx, i_idx]).astype(np.float64)
    y_beta = np.linalg.lstsq(design, centers[valid, 0].astype(np.float64), rcond=None)[0]
    x_beta = np.linalg.lstsq(design, centers[valid, 1].astype(np.float64), rcond=None)[0]
    origin = np.array([y_beta[0], x_beta[0]], dtype=np.float64)
    col_vec = np.array([y_beta[1], x_beta[1]], dtype=np.float64)
    row_vec = np.array([y_beta[2], x_beta[2]], dtype=np.float64)
    return {
        "origin_y": float(origin[0]),
        "origin_x": float(origin[1]),
        "row_spacing": float(np.linalg.norm(row_vec)),
        "col_spacing": float(np.linalg.norm(col_vec)),
        "row_angle_deg": float(np.degrees(np.arctan2(row_vec[0], row_vec[1]))),
        "col_angle_deg": float(np.degrees(np.arctan2(col_vec[0], col_vec[1]))),
        "row_vec_y": float(row_vec[0]),
        "row_vec_x": float(row_vec[1]),
        "col_vec_y": float(col_vec[0]),
        "col_vec_x": float(col_vec[1]),
    }


def load_raw_options() -> dict[str, Any]:
    """Load current production raw-calibration defaults without changing configs."""
    config = load_config(ROOT / "configs" / "dataset_20251222.py")
    return config["raw_calib_options"]


def group_asset_paths(group: str) -> dict[str, Path]:
    out_dir = GROUPS[group]["out_dir"]
    return {
        "out_dir": out_dir,
        "slope": out_dir / "slope_map.tif",
        "bias": out_dir / "bias_map.tif",
        "fits": out_dir / "fits_map.tif",
        "centers": out_dir / "mla_centers_ideal.npy",
        "mask": out_dir / "full_img_mask.tif",
        "patch_stack_check": out_dir / "patch_stack_check.tif",
        "summary": out_dir / "bad_pixel_mask_summary.txt",
    }


def run_group(group: str, raw_options: dict[str, Any], *, force: bool) -> None:
    """Run the current raw-calibration components into an isolated group dir."""
    paths = group_asset_paths(group)
    out_dir = paths["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_dir = prepare_sum_dir(group)

    if force or not (paths["slope"].exists() and paths["bias"].exists() and paths["fits"].exists()):
        print(f"[run] {group}: ext_slope from {sum_dir}")
        ext_slope.run(
            sum_dir,
            out_dir,
            exposure_time=raw_options["ext_slope"]["exposure_time"],
            sat_threshold=raw_options["ext_slope"]["sat_threshold"],
            low_threshold=raw_options["ext_slope"]["low_threshold"],
        )
    else:
        print(f"[skip] {group}: slope/bias/fits already exist")

    if force or not paths["centers"].exists():
        print(f"[run] {group}: mla_calibration")
        mla_calibration.run(paths["slope"], out_dir, **raw_options["mla_calibration"])
    else:
        print(f"[skip] {group}: centers already exist")

    if force or not (paths["mask"].exists() and paths["patch_stack_check"].exists() and paths["summary"].exists()):
        print(f"[run] {group}: ext_bad_pixels")
        ext_bad_pixels.run(
            out_dir,
            out_dir,
            paths["centers"],
            **raw_options["ext_bad_pixels"],
        )
    else:
        print(f"[skip] {group}: full_img_mask diagnostics already exist")


def inspect_inputs() -> list[dict[str, Any]]:
    """Inspect the two white exposure stacks."""
    rows = []
    for group, info in GROUPS.items():
        sum_dir = info["sum_dir"]
        tif_files = sorted(sum_dir.glob("*.tif"), key=lambda p: float(p.stem))
        readable, bad = readable_tif_files(sum_dir)
        first = tifffile.imread(readable[0]) if readable else None
        rows.append(
            {
                "group": group,
                "sum_dir": str(sum_dir),
                "tif_count": len(tif_files),
                "readable_tif_count": len(readable),
                "bad_tifs": ", ".join(path.name for path in bad),
                "first": tif_files[0].name if tif_files else "",
                "last": tif_files[-1].name if tif_files else "",
                "shape": tuple(first.shape) if first is not None else None,
                "dtype": str(first.dtype) if first is not None else "",
                "direct_ext_slope": bool(tif_files) and not bad,
            }
        )
    return rows


def readable_tif_files(sum_dir: Path) -> tuple[list[Path], list[Path]]:
    """Split numeric-stem TIFF files into readable and bad files."""
    readable = []
    bad = []
    tif_files = sorted(sum_dir.glob("*.tif"), key=lambda p: float(p.stem))
    for path in tif_files:
        try:
            with tifffile.TiffFile(path) as tif:
                _ = tif.series[0].shape
            readable.append(path)
        except Exception:
            bad.append(path)
    return readable, bad


def prepare_sum_dir(group: str) -> Path:
    """Return a sum dir that ext_slope can read, staging readable TIFFs if needed."""
    source_dir = GROUPS[group]["sum_dir"]
    readable, bad = readable_tif_files(source_dir)
    if not bad:
        return source_dir

    stage_dir = GROUPS[group]["out_dir"] / "readable_sum_tif"
    stage_dir.mkdir(parents=True, exist_ok=True)
    print(f"[stage] {group}: skipping bad TIFFs: {', '.join(path.name for path in bad)}")
    for src in readable:
        dst = stage_dir / src.name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            print(f"[stage] copy {src.name}")
            shutil.copy2(src, dst)
    (stage_dir / "README.txt").write_text(
        "Temporary readable TIFF stack for debug/white_1222_vs_1203_quick.py.\n"
        f"Source: {source_dir}\n"
        f"Skipped unreadable files: {', '.join(path.name for path in bad)}\n",
        encoding="utf-8",
    )
    return stage_dir


def compare_centers(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Compare ideal center grids directly and after removing global translation."""
    nr = min(a.shape[0], b.shape[0])
    nc = min(a.shape[1], b.shape[1])
    aa = a[:nr, :nc]
    bb = b[:nr, :nc]
    finite = (
        np.isfinite(aa[:, :, 0])
        & np.isfinite(aa[:, :, 1])
        & np.isfinite(bb[:, :, 0])
        & np.isfinite(bb[:, :, 1])
    )
    diff_yx = (bb - aa)[finite].astype(np.float64)
    shift = np.median(diff_yx, axis=0) if diff_yx.size else np.array([np.nan, np.nan])
    direct = vector_stats(diff_yx)
    detrended = vector_stats(diff_yx - shift[None, :]) if diff_yx.size else vector_stats(diff_yx)
    return {
        "shape_a": tuple(a.shape),
        "shape_b": tuple(b.shape),
        "overlap_shape": (nr, nc),
        "finite_overlap_count": int(finite.sum()),
        "median_shift_y": float(shift[0]),
        "median_shift_x": float(shift[1]),
        "direct": direct,
        "translation_removed": detrended,
        "lattice_a": fit_lattice_vectors(a),
        "lattice_b": fit_lattice_vectors(b),
    }


def local_bad_heatmap(mask: np.ndarray, patch_side: int = 9) -> np.ndarray:
    """Count bad pixels by local MLA position."""
    h = (mask.shape[0] // patch_side) * patch_side
    w = (mask.shape[1] // patch_side) * patch_side
    cropped = mask[:h, :w].astype(bool)
    return cropped.reshape(h // patch_side, patch_side, w // patch_side, patch_side).sum(axis=(0, 2))


def per_mla_bad_counts(mask: np.ndarray, patch_side: int = 9) -> np.ndarray:
    """Return bad-pixel count per MLA patch."""
    h = (mask.shape[0] // patch_side) * patch_side
    w = (mask.shape[1] // patch_side) * patch_side
    cropped = mask[:h, :w].astype(bool)
    return cropped.reshape(h // patch_side, patch_side, w // patch_side, patch_side).sum(axis=(1, 3))


def edge_ring_rows(counts: np.ndarray) -> list[dict[str, Any]]:
    """Summarize bad counts by MLA edge ring."""
    nr, nc = counts.shape
    rows = []
    yy, xx = np.indices((nr, nc))
    ring = np.minimum.reduce([yy, xx, nr - 1 - yy, nc - 1 - xx])
    for ring_id in range(int(ring.max()) + 1):
        mask = ring == ring_id
        bad_pixels = int(counts[mask].sum())
        rows.append(
            {
                "ring": ring_id,
                "mla_count": int(mask.sum()),
                "bad_pixels": bad_pixels,
                "bad_fraction": bad_pixels / float(mask.sum() * 81),
                "whole_mla_count": int((counts[mask] == 81).sum()),
                "ge_20_bad_count": int((counts[mask] >= 20).sum()),
            }
        )
    return rows


def compare_masks(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Compare full image masks on the shared crop."""
    aa = a.astype(bool)
    bb = b.astype(bool)
    nr = min(aa.shape[0], bb.shape[0])
    nc = min(aa.shape[1], bb.shape[1])
    ac = aa[:nr, :nc]
    bc = bb[:nr, :nc]
    inter = ac & bc
    union = ac | bc
    xor = ac ^ bc
    return {
        "shape_a": tuple(aa.shape),
        "shape_b": tuple(bb.shape),
        "count_a": int(aa.sum()),
        "fraction_a": float(aa.mean()),
        "count_b": int(bb.sum()),
        "fraction_b": float(bb.mean()),
        "overlap_shape": (nr, nc),
        "intersection": int(inter.sum()),
        "union": int(union.sum()),
        "xor": int(xor.sum()),
        "jaccard": float(inter.sum() / union.sum()) if union.sum() else float("nan"),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a small list of dictionaries to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def analyze() -> dict[str, Any]:
    """Analyze generated assets and write sidecar CSV/NPY files."""
    assets = {group: group_asset_paths(group) for group in GROUPS}
    centers = {group: np.load(paths["centers"]) for group, paths in assets.items()}
    masks = {group: tifffile.imread(paths["mask"]).astype(bool) for group, paths in assets.items()}
    slopes = {group: tifffile.imread(paths["slope"]).astype(np.float32) for group, paths in assets.items()}

    group_names = list(GROUPS.keys())
    a_name, b_name = group_names[0], group_names[1]
    center_cmp = compare_centers(centers[a_name], centers[b_name])
    mask_cmp = compare_masks(masks[a_name], masks[b_name])

    slope_stats = {group: positive_slope_stats(slope) for group, slope in slopes.items()}
    median_ratio = slope_stats[b_name]["median"] / slope_stats[a_name]["median"]

    per_group_mask = {}
    for group, mask in masks.items():
        out_dir = assets[group]["out_dir"]
        heatmap = local_bad_heatmap(mask)
        counts = per_mla_bad_counts(mask)
        np.savetxt(out_dir / "local_9x9_bad_count_heatmap.csv", heatmap, fmt="%d", delimiter=",")
        np.save(out_dir / "bad_count_per_mla.npy", counts.astype(np.uint16))
        ring_rows = edge_ring_rows(counts)
        write_csv(out_dir / "edge_ring_mask_stats.csv", ring_rows)
        hist = np.bincount(counts.ravel().astype(np.int64), minlength=82)
        hist_rows = [{"bad_pixels_per_mla": idx, "mla_count": int(count)} for idx, count in enumerate(hist) if count]
        write_csv(out_dir / "bad_pixels_per_mla_hist.csv", hist_rows)
        per_group_mask[group] = {
            "heatmap": heatmap,
            "ring_rows": ring_rows,
            "whole_mla_count": int((counts == 81).sum()),
            "ge_20_bad_count": int((counts >= 20).sum()),
        }

    return {
        "inputs": inspect_inputs(),
        "center_cmp": center_cmp,
        "mask_cmp": mask_cmp,
        "slope_stats": slope_stats,
        "slope_median_ratio_1222_over_1203": float(median_ratio),
        "per_group_mask": per_group_mask,
    }


def fmt_float(value: float) -> str:
    """Format floats compactly for markdown."""
    if not np.isfinite(value):
        return "nan"
    return f"{value:.6g}"


def write_report(result: dict[str, Any]) -> None:
    """Write a quick markdown report."""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 1222 vs 1203 White Quick Compare",
        "",
        "This is an isolated debug experiment. It does not modify production configs or formal assets.",
        "",
        "## Inputs",
        "",
        "| group | tif_count | readable | bad_tifs | first | last | shape | dtype | direct_ext_slope |",
        "|---|---:|---:|---|---|---|---|---|---|",
    ]
    for row in result["inputs"]:
        lines.append(
            f"| {row['group']} | {row['tif_count']} | {row['readable_tif_count']} | {row['bad_tifs']} | "
            f"{row['first']} | {row['last']} | {row['shape']} | {row['dtype']} | {row['direct_ext_slope']} |"
        )

    cc = result["center_cmp"]
    lines.extend(
        [
            "",
            "## Centers Ideal",
            "",
            f"- shape 1203: `{cc['shape_a']}`",
            f"- shape 1222: `{cc['shape_b']}`",
            f"- finite overlap count: `{cc['finite_overlap_count']}`",
            f"- median shift 1222 - 1203: dy={fmt_float(cc['median_shift_y'])}, dx={fmt_float(cc['median_shift_x'])}",
            "",
            "| metric | mean | median | p95 | max |",
            "|---|---:|---:|---:|---:|",
            f"| direct norm | {fmt_float(cc['direct']['mean'])} | {fmt_float(cc['direct']['median'])} | {fmt_float(cc['direct']['p95'])} | {fmt_float(cc['direct']['max'])} |",
            f"| after median translation removal | {fmt_float(cc['translation_removed']['mean'])} | {fmt_float(cc['translation_removed']['median'])} | {fmt_float(cc['translation_removed']['p95'])} | {fmt_float(cc['translation_removed']['max'])} |",
            "",
            "| group | row_spacing | col_spacing | row_angle_deg | col_angle_deg | origin_y | origin_x |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label, lattice in [("20251203_sum", cc["lattice_a"]), ("20251222_white", cc["lattice_b"])]:
        lines.append(
            f"| {label} | {fmt_float(lattice['row_spacing'])} | {fmt_float(lattice['col_spacing'])} | "
            f"{fmt_float(lattice['row_angle_deg'])} | {fmt_float(lattice['col_angle_deg'])} | "
            f"{fmt_float(lattice['origin_y'])} | {fmt_float(lattice['origin_x'])} |"
        )

    ms = result["mask_cmp"]
    lines.extend(
        [
            "",
            "## Full Image Mask",
            "",
            "| group | shape | count | fraction | whole_mla_count | ge_20_bad_mla_count |",
            "|---|---|---:|---:|---:|---:|",
            f"| 20251203_sum | {ms['shape_a']} | {ms['count_a']} | {fmt_float(ms['fraction_a'])} | "
            f"{result['per_group_mask']['20251203_sum']['whole_mla_count']} | {result['per_group_mask']['20251203_sum']['ge_20_bad_count']} |",
            f"| 20251222_white | {ms['shape_b']} | {ms['count_b']} | {fmt_float(ms['fraction_b'])} | "
            f"{result['per_group_mask']['20251222_white']['whole_mla_count']} | {result['per_group_mask']['20251222_white']['ge_20_bad_count']} |",
            "",
            "| intersection | union | xor | Jaccard |",
            "|---:|---:|---:|---:|",
            f"| {ms['intersection']} | {ms['union']} | {ms['xor']} | {fmt_float(ms['jaccard'])} |",
            "",
            "Sidecars per group: `local_9x9_bad_count_heatmap.csv`, `edge_ring_mask_stats.csv`, `bad_pixels_per_mla_hist.csv`, `bad_count_per_mla.npy`.",
            "",
            "## Slope Scale",
            "",
            "| group | min | p1 | p5 | median | p95 | p99 | p99.95 | max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for group, stats in result["slope_stats"].items():
        lines.append(
            f"| {group} | {fmt_float(stats['min'])} | {fmt_float(stats['p1'])} | {fmt_float(stats['p5'])} | "
            f"{fmt_float(stats['median'])} | {fmt_float(stats['p95'])} | {fmt_float(stats['p99'])} | "
            f"{fmt_float(stats['p99_95'])} | {fmt_float(stats['max'])} |"
        )

    ratio = result["slope_median_ratio_1222_over_1203"]
    lines.extend(
        [
            "",
            f"- median slope ratio 1222 / 1203: `{fmt_float(ratio)}`",
            "",
            "## Quick Interpretation",
            "",
        ]
    )
    if np.isfinite(ratio) and 0.85 <= ratio <= 1.15:
        lines.append(
            "The positive-slope median scale is close, so the production absolute patch-stack thresholds are likely comparable for this quick check."
        )
    else:
        lines.append(
            "The positive-slope median scale differs noticeably. Treat absolute residual thresholds in `full_img_mask` as scale-sensitive before drawing a final conclusion."
        )
        lines.append(
            "A quick threshold sanity check is to scale `abs_residual_threshold` and `mad_floor` by the median slope ratio, then rerun only `ext_bad_pixels` into a separate experimental folder."
        )

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {REPORT_PATH}")


def require_assets() -> None:
    """Fail early if generated assets are missing."""
    missing = []
    for group in GROUPS:
        paths = group_asset_paths(group)
        for key in ["slope", "bias", "fits", "centers", "mask", "patch_stack_check", "summary"]:
            if not paths[key].exists():
                missing.append(str(paths[key]))
    if missing:
        raise FileNotFoundError("Missing generated assets:\n" + "\n".join(missing))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["inspect", "run", "analyze", "all"], default="all")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.mode in {"inspect", "all"}:
        for row in inspect_inputs():
            print(row)

    if args.mode in {"run", "all"}:
        raw_options = load_raw_options()
        for group in GROUPS:
            run_group(group, raw_options, force=args.force)

    if args.mode in {"analyze", "all"}:
        require_assets()
        result = analyze()
        write_report(result)


if __name__ == "__main__":
    main()
