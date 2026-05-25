"""Compare two disparity estimation methods on a checkerboard light-field stack:

Method A (baseline): Detect checkerboard corners independently in each view,
    match by board position, compute disparity = dx/du via linear fit.
Method B (EPI slope): Detect corners only in the center view, extract EPI
    slices at each corner, estimate slope directly from the EPI image using
    the structure-tensor method.

Usage:
    python debug/epi_slope_vs_perview.py --stack "D:\BBNC\Dataset\20251222\checkboard_remap\00002.tif"
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile as tif


# ── helpers ──────────────────────────────────────────────────────────────────

NNUM = 9
CENTER_VIEWIDX = (NNUM // 2) * NNUM + NNUM // 2  # 40


def to_uint8(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        return image
    arr = image.astype(np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    lo, hi = np.percentile(finite, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((arr - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def candidate_patterns() -> list[tuple[int, int]]:
    preferred = [(11, 8), (10, 7), (9, 6), (8, 6), (7, 6), (12, 8), (13, 9)]
    broad = [(c, r) for c in range(4, 15) for r in range(4, 11)]
    seen: set[tuple[int, int]] = set()
    out: list[tuple[int, int]] = []
    for item in preferred + broad:
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out


def detect_corners(gray: np.ndarray, pattern_size: tuple[int, int] | None):
    """Detect checkerboard corners. Returns (corners_xy, pattern_size) or raises."""
    sizes = [pattern_size] if pattern_size else candidate_patterns()
    flags_sb = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    for size in sizes:
        ok, corners = cv2.findChessboardCornersSB(gray, size, flags=flags_sb)
        if not ok:
            ok, corners = cv2.findChessboardCorners(gray, size, flags=flags)
            if ok:
                corners = cv2.cornerSubPix(
                    gray, corners, (7, 7), (-1, -1),
                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001),
                )
        if ok and corners is not None:
            return corners.reshape(-1, 2).astype(np.float32), size
    return None, None


# ── Method A: per-view independent detection ─────────────────────────────────

def method_a_perview(stack: np.ndarray, pattern_size: tuple[int, int] | None):
    """Detect corners in each view independently, match by board order, fit slope."""
    n_views = stack.shape[0]
    # Detect in all views
    all_corners: dict[int, np.ndarray] = {}
    detected_pattern = None
    for idx in range(n_views):
        gray = to_uint8(stack[idx])
        corners, pat = detect_corners(gray, pattern_size or detected_pattern)
        if corners is not None:
            all_corners[idx] = corners
            if detected_pattern is None:
                detected_pattern = pat
    if detected_pattern is None:
        raise RuntimeError("Cannot detect checkerboard in any view")

    n_corners = detected_pattern[0] * detected_pattern[1]
    center_corners = all_corners.get(CENTER_VIEWIDX)
    if center_corners is None:
        raise RuntimeError("Cannot detect corners in center view")

    # For each corner, fit slope dx/du and dy/dv across views
    # Use horizontal line (v=4, u=0..8) for dx/du
    # Use vertical line (v=0..8, u=4) for dy/dv
    h_viewidxs = [4 * NNUM + u for u in range(NNUM)]  # same row as center
    v_viewidxs = [v * NNUM + 4 for v in range(NNUM)]  # same col as center
    h_offsets = np.arange(NNUM, dtype=np.float64) - NNUM // 2  # [-4..4]
    v_offsets = np.arange(NNUM, dtype=np.float64) - NNUM // 2

    def robust_polyfit1(offsets, values):
        """polyfit deg=1 with one round of 3-MAD outlier rejection."""
        off = np.asarray(offsets)
        val = np.asarray(values)
        if len(off) < 3:
            return float("nan")
        coef = np.polyfit(off, val, 1)
        resid = np.abs(val - np.polyval(coef, off))
        med_r = float(np.median(resid))
        mad_r = float(np.median(np.abs(resid - med_r)))
        threshold = max(med_r + 4.0 * max(mad_r, 0.5), 3.0)
        keep = resid < threshold
        if np.sum(keep) < 3:
            return coef[0]
        coef2 = np.polyfit(off[keep], val[keep], 1)
        return float(coef2[0])

    slopes_h = np.full(n_corners, np.nan, dtype=np.float64)  # dx/du
    slopes_v = np.full(n_corners, np.nan, dtype=np.float64)  # dy/dv

    for cid in range(n_corners):
        # Horizontal: dx vs u
        xs, us = [], []
        for i, vidx in enumerate(h_viewidxs):
            if vidx in all_corners:
                xs.append(float(all_corners[vidx][cid, 0]))
                us.append(h_offsets[i])
        if len(xs) >= 3:
            slopes_h[cid] = robust_polyfit1(us, xs)

        # Vertical: dy vs v
        ys, vs = [], []
        for i, vidx in enumerate(v_viewidxs):
            if vidx in all_corners:
                ys.append(float(all_corners[vidx][cid, 1]))
                vs.append(v_offsets[i])
        if len(ys) >= 3:
            slopes_v[cid] = robust_polyfit1(vs, ys)

    return center_corners, slopes_h, slopes_v, detected_pattern, all_corners


# ── Method B: EPI slope from center-view corners ─────────────────────────────

def _track_corner_2d(
    center_view: np.ndarray,
    target_view: np.ndarray,
    corner_xy: np.ndarray,
    template_radius: int = 8,
    search_radius: int = 20,
) -> tuple[float, float, float]:
    """Track a corner from center_view to target_view using 2D NCC.

    Returns (dx, dy, score) where dx/dy is the displacement from the
    center-view corner position to the matched position in target_view.
    """
    h, w = center_view.shape[:2]
    cx = int(round(float(corner_xy[0])))
    cy = int(round(float(corner_xy[1])))
    r = template_radius
    s = search_radius

    # Bounds check for template and search window
    if (cx - r < 0 or cx + r + 1 > w or cy - r < 0 or cy + r + 1 > h or
            cx - s < 0 or cx + s + 1 > w or cy - s < 0 or cy + s + 1 > h):
        return float("nan"), float("nan"), float("nan")

    template = center_view[cy - r:cy + r + 1, cx - r:cx + r + 1].astype(np.float32)
    search = target_view[cy - s:cy + s + 1, cx - s:cx + s + 1].astype(np.float32)

    if template.std() < 1.0:
        return float("nan"), float("nan"), float("nan")

    response = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(response)
    px, py = int(max_loc[0]), int(max_loc[1])

    # Parabolic sub-pixel refinement
    rh, rw = response.shape
    sub_x, sub_y = 0.0, 0.0
    if 0 < px < rw - 1:
        a, b, c = float(response[py, px - 1]), float(response[py, px]), float(response[py, px + 1])
        d = a - 2 * b + c
        if abs(d) > 1e-12:
            sub_x = np.clip(0.5 * (a - c) / d, -1.0, 1.0)
    if 0 < py < rh - 1:
        a, b, c = float(response[py - 1, px]), float(response[py, px]), float(response[py + 1, px])
        d = a - 2 * b + c
        if abs(d) > 1e-12:
            sub_y = np.clip(0.5 * (a - c) / d, -1.0, 1.0)

    # response is (2*(s-r)+1, 2*(s-r)+1); when no shift, peak is at center
    zero_x = (response.shape[1] - 1) / 2.0
    zero_y = (response.shape[0] - 1) / 2.0
    dx = (px + sub_x) - zero_x
    dy = (py + sub_y) - zero_y
    return float(dx), float(dy), float(max_val)


def method_b_epi(stack: np.ndarray, center_corners: np.ndarray,
                 half_window: int = 20, template_hw: int = 8):
    """Track each center-view corner into all angular views via 2D NCC, fit EPI slope."""
    h_viewidxs = [4 * NNUM + u for u in range(NNUM)]
    v_viewidxs = [v * NNUM + 4 for v in range(NNUM)]
    center_a = NNUM // 2

    center_h_view = stack[h_viewidxs[center_a]]
    center_v_view = stack[v_viewidxs[center_a]]

    n_corners = len(center_corners)
    slopes_h = np.full(n_corners, np.nan, dtype=np.float64)
    slopes_v = np.full(n_corners, np.nan, dtype=np.float64)

    for cid in range(n_corners):
        corner = center_corners[cid]

        # ── Horizontal slope (dx/du) ──
        shifts_x = np.full(NNUM, np.nan)
        for ai, vidx in enumerate(h_viewidxs):
            dx, dy, sc = _track_corner_2d(
                center_h_view, stack[vidx], corner,
                template_radius=template_hw, search_radius=half_window)
            if np.isfinite(sc) and sc > 0.3:
                shifts_x[ai] = dx
        valid = np.isfinite(shifts_x)
        if np.sum(valid) >= 4:
            ang = np.arange(NNUM, dtype=np.float64) - center_a
            coef = np.polyfit(ang[valid], shifts_x[valid], 1)
            slopes_h[cid] = coef[0]

        # ── Vertical slope (dy/dv) ──
        shifts_y = np.full(NNUM, np.nan)
        for ai, vidx in enumerate(v_viewidxs):
            dx, dy, sc = _track_corner_2d(
                center_v_view, stack[vidx], corner,
                template_radius=template_hw, search_radius=half_window)
            if np.isfinite(sc) and sc > 0.3:
                shifts_y[ai] = dy
        valid = np.isfinite(shifts_y)
        if np.sum(valid) >= 4:
            ang = np.arange(NNUM, dtype=np.float64) - center_a
            coef = np.polyfit(ang[valid], shifts_y[valid], 1)
            slopes_v[cid] = coef[0]

    return slopes_h, slopes_v


# ── Visualization ────────────────────────────────────────────────────────────

def save_epi_preview(stack: np.ndarray, center_corners: np.ndarray,
                     slopes_a_h, slopes_b_h, output_dir: Path,
                     half_window: int = 20, n_preview: int = 6):
    """Save a few horizontal EPI images with overlaid slope lines."""
    output_dir.mkdir(parents=True, exist_ok=True)
    h_viewidxs = [4 * NNUM + u for u in range(NNUM)]
    h, w = stack.shape[1], stack.shape[2]
    # Pick corners near the center of the image
    img_center = np.array([w / 2, h / 2], dtype=np.float32)
    dists = np.sqrt(np.sum((center_corners - img_center) ** 2, axis=1))
    preview_ids = np.argsort(dists)[:n_preview].tolist()

    for cid in preview_ids:
        cx = int(round(float(center_corners[cid, 0])))
        cy = int(round(float(center_corners[cid, 1])))
        x0 = cx - half_window
        x1 = cx + half_window + 1
        if x0 < 0 or x1 > w:
            continue
        rows = [stack[vidx, cy, x0:x1] for vidx in h_viewidxs]
        epi = np.stack(rows, axis=0)
        # Normalize and upscale
        scale = 8
        epi_u8 = to_uint8(epi)
        epi_big = cv2.resize(epi_u8, (epi_u8.shape[1] * scale, epi_u8.shape[0] * scale),
                             interpolation=cv2.INTER_NEAREST)
        canvas = cv2.cvtColor(epi_big, cv2.COLOR_GRAY2BGR)
        center_a = NNUM // 2
        # Draw method A slope (green)
        sa = slopes_a_h[cid]
        if np.isfinite(sa):
            pts = []
            for a in range(NNUM):
                px = int(round((half_window + sa * (a - center_a) + 0.5) * scale))
                py = int(round((a + 0.5) * scale))
                pts.append([px, py])
            cv2.polylines(canvas, [np.array(pts)], False, (0, 255, 0), 2, cv2.LINE_AA)
        # Draw method B slope (red)
        sb = slopes_b_h[cid]
        if np.isfinite(sb):
            pts = []
            for a in range(NNUM):
                px = int(round((half_window + sb * (a - center_a) + 0.5) * scale))
                py = int(round((a + 0.5) * scale))
                pts.append([px, py])
            cv2.polylines(canvas, [np.array(pts)], False, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"cid={cid} A(green)={sa:.3f} B(red)={sb:.3f}",
                    (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(output_dir / f"epi_h_corner_{cid:04d}.png"), canvas)


def plot_comparison(slopes_a, slopes_b, label: str, output_path: Path):
    valid = np.isfinite(slopes_a) & np.isfinite(slopes_b)
    sa, sb = slopes_a[valid], slopes_b[valid]
    if len(sa) == 0:
        print(f"  {label}: no valid pairs to compare")
        return
    diff = sb - sa
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    corr = float(np.corrcoef(sa, sb)[0, 1]) if len(sa) > 2 else float("nan")
    print(f"  {label}: N={len(sa)}, RMSE={rmse:.4f}px, MAE={mae:.4f}px, corr={corr:.6f}")
    print(f"    Method A  mean={np.mean(sa):.4f} std={np.std(sa):.4f}")
    print(f"    Method B  mean={np.mean(sb):.4f} std={np.std(sb):.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=130)
    # Scatter
    ax = axes[0]
    ax.scatter(sa, sb, s=10, alpha=0.5)
    lims = [min(sa.min(), sb.min()) - 0.5, max(sa.max(), sb.max()) + 0.5]
    ax.plot(lims, lims, "k--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel(f"Method A (per-view) {label}")
    ax.set_ylabel(f"Method B (EPI slope) {label}")
    ax.set_title(f"Scatter  (corr={corr:.4f})")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    # Histogram of diff
    ax = axes[1]
    ax.hist(diff, bins=40, edgecolor="black", linewidth=0.5, alpha=0.7)
    ax.axvline(0, color="red", linewidth=1)
    ax.set_xlabel("B - A (px)")
    ax.set_title(f"Diff histogram  RMSE={rmse:.4f}")
    ax.grid(True, alpha=0.3)

    # Bland-Altman
    ax = axes[2]
    avg = (sa + sb) / 2
    ax.scatter(avg, diff, s=10, alpha=0.5)
    ax.axhline(np.mean(diff), color="red", linewidth=1, label=f"mean={np.mean(diff):.4f}")
    ax.axhline(np.mean(diff) + 1.96 * np.std(diff), color="gray", linestyle="--", linewidth=0.8)
    ax.axhline(np.mean(diff) - 1.96 * np.std(diff), color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Average of A & B")
    ax.set_ylabel("B - A")
    ax.set_title("Bland-Altman")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.suptitle(f"{label} comparison: per-view detection vs EPI slope", fontsize=12)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    print(f"    Saved: {output_path}")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stack", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"debug\epi_slope_vs_perview"))
    parser.add_argument("--pattern-size", nargs=2, type=int, default=None,
                        metavar=("COLS", "ROWS"))
    parser.add_argument("--epi-half-window", type=int, default=30)
    args = parser.parse_args()

    print(f"Loading stack: {args.stack}")
    stack = tif.imread(args.stack)
    print(f"  shape={stack.shape}, dtype={stack.dtype}")
    assert stack.ndim == 3 and stack.shape[0] == NNUM * NNUM

    pattern = tuple(args.pattern_size) if args.pattern_size else None

    # ── Method A ──
    print("\n=== Method A: per-view independent corner detection ===")
    center_corners, slopes_a_h, slopes_a_v, det_pattern, all_corners = \
        method_a_perview(stack, pattern)
    n_detected = len(all_corners)
    n_total = NNUM * NNUM
    print(f"  Detected pattern: {det_pattern}")
    print(f"  Views with corners: {n_detected}/{n_total}")
    print(f"  Center corners: {len(center_corners)}")
    valid_h = np.sum(np.isfinite(slopes_a_h))
    valid_v = np.sum(np.isfinite(slopes_a_v))
    print(f"  Valid h-slopes: {valid_h}, valid v-slopes: {valid_v}")

    # ── Method B ──
    print("\n=== Method B: EPI slope at center-view corners ===")
    slopes_b_h, slopes_b_v = method_b_epi(stack, center_corners,
                                           half_window=args.epi_half_window)
    valid_bh = np.sum(np.isfinite(slopes_b_h))
    valid_bv = np.sum(np.isfinite(slopes_b_v))
    print(f"  Valid h-slopes: {valid_bh}, valid v-slopes: {valid_bv}")

    # ── Compare ──
    print("\n=== Comparison ===")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_comparison(slopes_a_h, slopes_b_h, "dx/du (horizontal)",
                    args.output_dir / "compare_h_slope.png")
    plot_comparison(slopes_a_v, slopes_b_v, "dy/dv (vertical)",
                    args.output_dir / "compare_v_slope.png")

    # ── EPI previews ──
    save_epi_preview(stack, center_corners, slopes_a_h, slopes_b_h,
                     args.output_dir / "epi_previews",
                     half_window=args.epi_half_window, n_preview=8)
    print(f"\nEPI previews saved to {args.output_dir / 'epi_previews'}")

    # ── Dump CSV ──
    csv_path = args.output_dir / "slope_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["corner_id", "cx", "cy",
                         "A_dxdu", "B_dxdu", "diff_h",
                         "A_dydv", "B_dydv", "diff_v"])
        for cid in range(len(center_corners)):
            writer.writerow([
                cid,
                f"{center_corners[cid, 0]:.2f}",
                f"{center_corners[cid, 1]:.2f}",
                f"{slopes_a_h[cid]:.4f}" if np.isfinite(slopes_a_h[cid]) else "",
                f"{slopes_b_h[cid]:.4f}" if np.isfinite(slopes_b_h[cid]) else "",
                f"{slopes_b_h[cid] - slopes_a_h[cid]:.4f}"
                if np.isfinite(slopes_a_h[cid]) and np.isfinite(slopes_b_h[cid]) else "",
                f"{slopes_a_v[cid]:.4f}" if np.isfinite(slopes_a_v[cid]) else "",
                f"{slopes_b_v[cid]:.4f}" if np.isfinite(slopes_b_v[cid]) else "",
                f"{slopes_b_v[cid] - slopes_a_v[cid]:.4f}"
                if np.isfinite(slopes_a_v[cid]) and np.isfinite(slopes_b_v[cid]) else "",
            ])
    print(f"CSV saved: {csv_path}")


if __name__ == "__main__":
    main()
