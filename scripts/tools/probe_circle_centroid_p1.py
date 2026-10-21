"""P1: intensity-centroid vs circle-edge disparity on the 13x13 cross9 circle target.

The theory page (docs/calibration/imaging_framework.md, section 5, proposition 3)
predicts two routes to the slope kink seen at the zero-disparity plane:
an estimator route (asymmetric view PSF seen by a non-centroid estimator; the
centroid stays linear) and an effective-window route (geometry itself differs by
defocus sign; the centroid kinks too).  This probe measures both observers on the
same frames and validates the centroid observer on synthetic targets first.

Centroid observer: one fixed circular window, centred on the centre-view circle
fit, radius 1.10 x inner-disk radius (inside the black ring), identical for all
nine views; per-view background = median of the 1.14-1.26 x radius annulus.
Optional flat field divides each view by the same-map white view.

Read-only: source RAW, stacks and calibration assets are not modified.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_20261019_circle_disparity import VIEW_OFFSETS, build_sampling_maps, extract_views, read_mono8
from circle_target_subpixel import locate_disk, measure_disk

UV = np.asarray(VIEW_OFFSETS, float)[:, ::-1]  # (du, dv) in image (x, y) order
WINDOW = 1.10
RING = (1.14, 1.26)

RUN_1019 = Path("runs/20261019_circle_disparity")
LOCAL_1019 = {
    1: RUN_1019 / "debug_raw/p01/point01.raw",
    2: RUN_1019 / "debug_raw/point02_cross9.npy",
    7: RUN_1019 / "debug_raw/p07/point07.raw",
    8: RUN_1019 / "debug_raw/point08.raw",
    9: RUN_1019 / "debug_raw/p09/point09.raw",
}
ROOT_1029 = Path("D:/BBNC/Dataset/20251029/lf/circle/chosenviews")
OBS_1029 = RUN_1019 / "diagnosis/historical_20251029_observers.json"


def reduce_disparity(xy) -> float:
    xy = np.asarray(xy, float)
    return float(-np.sum((xy - xy[4]) * UV) / np.sum(UV ** 2))


def centroid(view: np.ndarray, cx: float, cy: float, r_in: float, window: float = WINDOW,
             ring: tuple[float, float] = RING, plane: bool = False) -> tuple[np.ndarray, float, float]:
    """Background-subtracted intensity centroid inside a fixed disk window.

    plane=True first divides the patch by a plane fitted to the bright disk
    interior (cross arms and the brightest 0.5% excluded), removing any linear
    gain gradient that a white flat field left behind.
    """
    reach = int(np.ceil(ring[1] * r_in)) + 2
    x0, y0 = int(np.floor(cx)) - reach, int(np.floor(cy)) - reach
    x1, y1 = x0 + 2 * reach + 1, y0 + 2 * reach + 1
    if x0 < 0 or y0 < 0 or x1 > view.shape[1] or y1 > view.shape[0]:
        raise ValueError("Centroid window leaves the view")
    patch = view[y0:y1, x0:x1].astype(np.float64)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    rr = np.hypot(xx - cx, yy - cy)
    if plane:
        interior = rr <= .85 * r_in
        lo, hi = np.percentile(patch[interior], [5, 99.5])
        bright = interior & (patch > .5 * (lo + np.median(patch[interior]))) & (patch < hi)
        design = np.c_[np.ones(bright.sum()), xx[bright] - cx, yy[bright] - cy]
        coef = np.linalg.lstsq(design, patch[bright], rcond=None)[0]
        patch = patch / ((coef[0] + coef[1] * (xx - cx) + coef[2] * (yy - cy)) / coef[0])
    annulus = (rr >= ring[0] * r_in) & (rr <= ring[1] * r_in)
    background = float(np.median(patch[annulus]))
    inside = rr <= window * r_in
    weight = patch[inside] - background
    total = weight.sum()
    disk_level = float(np.median(patch[rr <= .5 * r_in]))
    return (np.array([np.sum(weight * xx[inside]), np.sum(weight * yy[inside])]) / total,
            background, background / max(disk_level, 1e-9))


def gain_gradient_bias(stack: np.ndarray, cx: float, cy: float, r_in: float) -> tuple[float, list]:
    """First-order centroid bias from view-dependent gain gradients left in the stack.

    For each side view, the ratio to the centre view over the uniform disk
    interior (cross edges and disk rim excluded) is fitted by a plane; its
    relative slope g biases that view's weighted centroid by g * var_w.  The
    target texture and its illumination move with the target and cancel in the
    ratio, so the plane measures only gain that stays fixed to the sensor.
    """
    reach = int(np.ceil(WINDOW * r_in)) + 2
    x0, y0 = int(np.floor(cx)) - reach, int(np.floor(cy)) - reach
    sl = (slice(y0, y0 + 2 * reach + 1), slice(x0, x0 + 2 * reach + 1))
    yy, xx = np.mgrid[sl].astype(np.float64)
    rr = np.hypot(xx - cx, yy - cy)
    center = stack[4][sl].astype(np.float64)
    interior = rr <= .85 * r_in
    level = np.median(center[interior])
    bright = (center > .6 * level) & interior
    bright = cv2.erode(bright.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    ring_bg = np.median(center[(rr >= RING[0] * r_in) & (rr <= RING[1] * r_in)])
    w = np.where(rr <= WINDOW * r_in, center - ring_bg, 0.0)
    mx, my = np.sum(w * xx) / w.sum(), np.sum(w * yy) / w.sum()
    var = np.array([np.sum(w * (xx - mx) ** 2), np.sum(w * (yy - my) ** 2)]) / w.sum()
    design = np.c_[np.ones(bright.sum()), xx[bright] - cx, yy[bright] - cy]
    shifts, grads = [], []
    for k in range(len(stack)):
        if k == 4:
            shifts.append(np.zeros(2)); grads.append([0.0, 0.0]); continue
        ratio = stack[k][sl].astype(np.float64)[bright] / center[bright]
        coef = np.linalg.lstsq(design, ratio, rcond=None)[0]
        g = coef[1:] / coef[0]
        shifts.append(g * var); grads.append(g.tolist())
    return reduce_disparity(np.asarray(shifts)), grads


CENTROID_VARIANTS = {
    # name: (stack, window, background annulus, plane normalisation)
    "raw": ("raw", WINDOW, RING, False),
    "flat": ("flat", WINDOW, RING, False),
    "flat_plane": ("flat", WINDOW, RING, True),
    "flat_w105": ("flat", 1.05, RING, False),
    "flat_w115": ("flat", 1.15, (1.18, 1.28), False),
}


def observe(views: np.ndarray, flat: np.ndarray | None = None, seed=None) -> dict:
    seed = locate_disk(views[4]) if seed is None else np.asarray(seed, float)
    fits = [measure_disk(v, seed) for v in views]
    if not all(f["valid"] for f in fits):
        raise ValueError("Edge fit quality failure")
    cx, cy, r_in = fits[4]["cx"], fits[4]["cy"], fits[4]["radius"]
    out = dict(edge_D=reduce_disparity([(f["cx"], f["cy"]) for f in fits]),
               center_xy=[cx, cy], radius=r_in)
    stacks = {"raw": views, "flat": None if flat is None else views / np.maximum(flat, 1e-6)}
    for name, (source, window, ring, plane) in CENTROID_VARIANTS.items():
        if stacks[source] is None:
            continue
        cents = [centroid(v, cx, cy, r_in, window, ring, plane) for v in stacks[source]]
        out[f"centroid_{name}_D"] = reduce_disparity([c[0] for c in cents])
        out[f"ring_to_disk_{name}"] = max(c[2] for c in cents)
    for source in ("raw", "flat"):
        if stacks[source] is None:
            continue
        bias, grads = gain_gradient_bias(stacks[source], cx, cy, r_in)
        out[f"gain_bias_{source}"] = bias
        out[f"gain_gradients_{source}"] = grads
        out[f"centroid_{source}_gaincorr_D"] = out[f"centroid_{source}_D"] - bias
    return out


# ---------------------------------------------------------------- synthetic

def render_view(shift_xy, size=480, ss=4, r=70.0, ring=93.0):
    """Supersampled target: bright disk, dark cross, dark ring, textured background."""
    n = size * ss
    g = (np.arange(n) + .5) / ss - .5
    xx, yy = np.meshgrid(g, g)
    c = size / 2 - .5
    x, y = xx - c - shift_xy[0], yy - c - shift_xy[1]
    rr = np.hypot(x, y)

    def cover(signed_distance):
        # Area coverage of a straight edge across one supersample: exact edge position, no quarter-pixel steps.
        return np.clip(signed_distance * ss + .5, 0, 1)

    img = 120 + 30 * np.sin(.21 * (xx - shift_xy[0])) * np.sin(.17 * (yy - shift_xy[1]))
    a_ring, a_disk = cover(ring - rr), cover(r - rr)
    a_arm = np.maximum(cover(np.minimum(7 - np.abs(x), .85 * r - np.abs(y))),
                       cover(np.minimum(7 - np.abs(y), .85 * r - np.abs(x))))
    img = img * (1 - a_ring) + 15.0 * a_ring
    img = img * (1 - a_disk) + 200.0 * a_disk
    img = img * (1 - a_arm * a_disk) + 20.0 * a_arm * a_disk
    return img.astype(np.float32)


def downsample(img, ss=4):
    h, w = img.shape
    return img.reshape(h // ss, ss, w // ss, ss).mean(axis=(1, 3))


def psf(kind, u, D, ss=4):
    """Per-view PSF at supersampled scale.

    ideal: Gaussian sigma 0.5 px.
    estimator: defocus disk whose radius grows with |D|, convolved with a fixed
      one-sided comatic tail along the view direction (sign follows u).  The tail
      is depth independent, so the centroid stays linear in D; the PSF shape is not.
    """
    size = 41 * ss // 4 * 2 + 1
    h = size // 2
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1] / ss
    if kind != "estimator" or not np.any(u):
        k = np.exp(-(xx ** 2 + yy ** 2) / (2 * .5 ** 2))
        return (k / k.sum()).astype(np.float32)
    radius = .4 + 4.0 * abs(D)
    disk = (np.hypot(xx, yy) <= radius).astype(np.float64)
    direction = np.asarray(u, float) / np.linalg.norm(u)
    t = xx * direction[0] + yy * direction[1]
    s = -xx * direction[1] + yy * direction[0]
    # Kept within the 7 px window margin so the window never truncates the PSF.
    tail = np.where((t >= 0) & (t <= 4) & (np.abs(s) <= .5), np.exp(-t / 1.0), 0.0)
    tail[h, h] += 1.5
    k = cv2.filter2D(disk, -1, tail / tail.sum(), borderType=cv2.BORDER_CONSTANT)
    return (k / k.sum()).astype(np.float32)


def synthetic(kind, D_true, gain_grad=0.0):
    rng = np.random.default_rng(7)
    views = []
    gains = []
    for du, dv in UV:
        if kind == "window":
            kappa = .65 if D_true > 0 else .93
            d_geo = kappa * D_true
        else:
            d_geo = D_true
        hi = render_view((-du * d_geo, -dv * d_geo))
        k = psf(kind, (du, dv), D_true)
        hi = cv2.filter2D(hi, -1, k, borderType=cv2.BORDER_REFLECT)
        v = downsample(hi)
        yy, xx = np.mgrid[:v.shape[0], :v.shape[1]]
        g = 1 + gain_grad * (du * (xx - 240) + dv * (yy - 240)) / 120
        views.append(v * g + rng.normal(0, .5, v.shape))
        gains.append(g)
    return np.asarray(views, np.float32), np.asarray(gains, np.float32)


def fit_sides(inv_z, D, z0=None):
    """Fit D = A/Z + C on each side of the zero-disparity plane of the full fit."""
    X = np.c_[inv_z, np.ones_like(inv_z)]
    full = np.linalg.lstsq(X, D, rcond=None)[0]
    z0 = -full[0] / full[1] if z0 is None else z0
    out = dict(all=dict(A=float(full[0]), C=float(full[1]), Z0=float(z0), n=int(len(D))))
    for name, sel in [("front", inv_z > 1 / z0), ("behind", inv_z < 1 / z0)]:
        if sel.sum() >= 3:
            b = np.linalg.lstsq(X[sel], D[sel], rcond=None)[0]
            res = D[sel] - X[sel] @ b
            out[name] = dict(A=float(b[0]), C=float(b[1]), n=int(sel.sum()),
                             rms=float(np.sqrt(np.mean(res ** 2))))
        else:
            out[name] = dict(n=int(sel.sum()))
    return out


def run_synthetic():
    D_grid = np.round(np.linspace(-.4, .4, 9), 3)
    D_grid = D_grid[D_grid != 0]
    results = {}
    for kind, grad in [("ideal", 0.0), ("ideal_gain", .04), ("estimator", 0.0), ("window", 0.0)]:
        rows = []
        for D in D_grid:
            views, gains = synthetic(kind if kind != "ideal_gain" else "ideal", D, grad)
            obs = observe(views, flat=gains)
            rows.append(dict(D_true=float(D), **{k: obs[k] for k in obs if k.endswith("_D")}))
        arr = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        summary = {}
        for key in [k for k in arr if k != "D_true"]:
            pos, neg = arr["D_true"] > 0, arr["D_true"] < 0
            sp = np.polyfit(arr["D_true"][pos], arr[key][pos], 1)[0]
            sn = np.polyfit(arr["D_true"][neg], arr[key][neg], 1)[0]
            summary[key] = dict(slope_positive=float(sp), slope_negative=float(sn),
                                max_abs_error_vs_true=float(np.max(np.abs(arr[key] - arr["D_true"]))))
        results[kind] = dict(rows=rows, summary=summary)
        print(kind, {k: (round(v["slope_positive"], 4), round(v["slope_negative"], 4)) for k, v in summary.items()}, flush=True)
    return results


# ---------------------------------------------------------------- real data

def run_1019():
    centers = np.load(RUN_1019 / "validated_inner_disk/mla_centers_ideal.npy")
    maps_x, maps_y, _, _ = build_sampling_maps(centers)
    whites = sorted((RUN_1019 / "source_white").glob("*.raw"))
    white = np.mean([read_mono8(p).astype(np.float32) for p in whites], axis=0)
    white_views = extract_views(white, maps_x, maps_y)
    stored = np.load(RUN_1019 / "validated_inner_disk/disparity_per_frame.npy")
    summary = list(csv.DictReader(open(RUN_1019 / "validated_inner_disk/point_summary.csv", encoding="utf-8-sig")))
    laser = {int(r["point"]): float(r["laser_m"]) for r in summary}
    rows = []
    for point, path in LOCAL_1019.items():
        views = np.load(path) if path.suffix == ".npy" else extract_views(read_mono8(path), maps_x, maps_y)
        obs = observe(views, flat=white_views)
        repeat = int(np.argmin(np.abs(stored[point - 1] - obs["edge_D"])))
        obs.update(point=point, laser_m=laser[point], source=str(path), matched_repeat=repeat + 1,
                   edge_reproduction_error=float(obs["edge_D"] - stored[point - 1, repeat]))
        rows.append(obs)
        print("1019", point, {k: round(v, 5) for k, v in obs.items() if k.endswith("_D") or k.endswith("_error")}, flush=True)
    return rows, laser, stored


def run_1019_full(stack_dir: Path):
    """All 21 points x 5 frames from the P16 view stacks (same centres and maps as the scene stage)."""
    centers = np.load(RUN_1019 / "validated_inner_disk/mla_centers_ideal.npy")
    maps_x, maps_y, _, _ = build_sampling_maps(centers)
    whites = sorted((RUN_1019 / "source_white").glob("*.raw"))
    white_views = extract_views(np.mean([read_mono8(p).astype(np.float32) for p in whites], axis=0), maps_x, maps_y)
    stored = np.load(RUN_1019 / "validated_inner_disk/disparity_per_frame.npy")
    laser = {int(r["point"]): float(r["laser_m"]) for r in
             csv.DictReader(open(RUN_1019 / "validated_inner_disk/point_summary.csv", encoding="utf-8-sig"))}
    rows = []
    for point in range(1, 22):
        for rep in range(1, 6):
            views = np.load(stack_dir / f"{point:02d}_{rep:02d}.npy")
            obs = observe(views, flat=white_views)
            obs = {k: v for k, v in obs.items() if not k.startswith("gain_gradients")}
            obs.update(point=point, repeat=rep, laser_m=laser[point],
                       edge_reproduction_error=float(obs["edge_D"] - stored[point - 1, rep - 1]))
            rows.append(obs)
        last = rows[-5:]
        print("1019 full", point, laser[point], "edge %.4f flat %.4f raw_corr %.4f max|edge-stored| %.1e" % (
            np.median([r["edge_D"] for r in last]), np.median([r["centroid_flat_D"] for r in last]),
            np.median([r["centroid_raw_gaincorr_D"] for r in last]),
            max(abs(r["edge_reproduction_error"]) for r in last)), flush=True)
    keys = ["edge_D", "centroid_flat_D", "centroid_raw_gaincorr_D", "centroid_flat_gaincorr_D",
            "centroid_flat_w105_D", "centroid_flat_w115_D"]
    points = sorted({r["point"] for r in rows})
    inv = np.array([1 / laser[p] for p in points])
    med = {k: np.array([np.median([r[k] for r in rows if r["point"] == p]) for p in points]) for k in keys}
    z0 = fit_sides(inv, med["edge_D"])["all"]["Z0"]
    fits = {k: fit_sides(inv, med[k], z0=z0) for k in keys}
    return dict(rows=rows, point_medians={k: v.tolist() for k, v in med.items()},
                laser_m=[laser[p] for p in points], split_zero_plane_m=z0, fits=fits)


def run_1029():
    records = [r for r in json.load(open(OBS_1029, encoding="utf-8")) if "error" not in r]
    rows, failures = [], []
    for r in records:
        views = tifffile.imread(ROOT_1029 / f"{int(r['point']):02d}.tif").astype(np.float32)
        fit4 = r["fits"][4]
        cx, cy = fit4["circle_xy"]
        row = dict(point=int(r["point"]), Z_reference=float(r["Z_reference"]),
                   edge_D=float(r["circle_D"]), ECC_D=float(r["ECC_D"]),
                   LK_D=None if r["LK_D"] is None else float(r["LK_D"]))
        try:
            for name, plane in [("saved", False), ("saved_plane", True)]:
                cents = [centroid(v, cx, cy, fit4["radius"], plane=plane) for v in views]
                row[f"centroid_{name}_D"] = reduce_disparity([c[0] for c in cents])
                row[f"ring_to_disk_{name}"] = max(c[2] for c in cents)
        except ValueError as e:
            failures.append(dict(point=row["point"], Z_reference=row["Z_reference"], error=str(e)))
            continue
        rows.append(row)
    print("1029 centroid", len(rows), "measured;", failures, flush=True)
    return rows, failures


def plot_results(result: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False,
                         "font.size": 9, "axes.edgecolor": "#8a8984", "axes.labelcolor": "#0b0b0b",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    blue, orange, aqua, gray = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b2"
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8), facecolor="#fcfcfb")
    for ax in axes.flat:
        ax.set_facecolor("#fcfcfb")
        ax.grid(color="#e7e6e2", linewidth=.6)
        ax.spines[["top", "right"]].set_visible(False)

    for ax, kind, title in [(axes[0, 0], "estimator", "合成：估计泛函途径（PSF离焦前后不对称）"),
                            (axes[0, 1], "window", "合成：有效窗口途径（两侧几何增益0.65/0.93）")]:
        rows = result["synthetic"][kind]["rows"]
        t = np.array([r["D_true"] for r in rows])
        ax.plot(t, t, color=gray, linewidth=1, linestyle="--", label="真值")
        ax.plot(t, [r["edge_D"] for r in rows], "o-", color=blue, linewidth=2, markersize=6, label="圆边拟合")
        ax.plot(t, [r["centroid_flat_D"] for r in rows], "s-", color=orange, linewidth=2, markersize=6, label="强度质心")
        ax.set(title=title, xlabel="真实视差 D（px/角步）", ylabel="观察器读数 D（px/角步）")
        ax.legend(frameon=False, loc="upper left")

    ax = axes[1, 0]
    d19 = result["data_1019"]
    ref = d19["fits"]["edge_D_all21_reference"]
    stored = np.load(RUN_1019 / "validated_inner_disk/disparity_per_frame.npy")
    laser = [float(r["laser_m"]) for r in csv.DictReader(open(RUN_1019 / "validated_inner_disk/point_summary.csv", encoding="utf-8-sig"))]
    ax.scatter(1 / np.array(laser), np.median(stored, axis=1), s=14, color=gray, label="圆边，全部21点（5帧中位）", zorder=1)
    inv = np.array([1 / r["laser_m"] for r in d19["rows"]])
    xs = np.linspace(inv.min() - .002, inv.max() + .002, 50)
    for key, color, marker, label in [("edge_D", blue, "o", "圆边拟合"),
                                      ("centroid_flat_D", orange, "s", "质心（白场平场）"),
                                      ("centroid_raw_gaincorr_D", aqua, "^", "质心（视角比值增益修正）")]:
        f = d19["fits"][key]["front"]
        ax.scatter(inv, [r[key] for r in d19["rows"]], s=46, color=color, marker=marker, zorder=3,
                   edgecolor="#fcfcfb", linewidth=1.5, label=f"{label}：A={f['A']:.1f} px·m")
        ax.plot(xs, f["A"] * xs + f["C"], color=color, linewidth=1.5, zorder=2)
    ax.axhline(0, color="#8a8984", linewidth=.8)
    ax.set(title="1019：本机5帧（全在零视差面之前）", xlabel="1 / 激光距离（m⁻¹）", ylabel="D（px/角步）")
    ax.legend(frameon=False, loc="upper left", fontsize=8)

    ax = axes[1, 1]
    d29 = result["data_1029"]
    z = np.array([r["Z_reference"] for r in d29["rows"]])
    for key, color, marker, label in [("edge_D", blue, "o", "圆边拟合"), ("centroid_saved_D", orange, "s", "强度质心"),
                                      ("ECC_D", aqua, "^", "内部纹理ECC")]:
        f = d29["fits"][key]["all"]
        ax.scatter(1 / z, [r[key] for r in d29["rows"]], s=30, color=color, marker=marker, zorder=3,
                   edgecolor="#fcfcfb", linewidth=1.2, label=f"{label}：A={f['A']:.1f} px·m")
        xs = np.linspace((1 / z).min(), (1 / z).max(), 50)
        ax.plot(xs, f["A"] * xs + f["C"], color=color, linewidth=1.5, zorder=2)
    ax.axhline(0, color="#8a8984", linewidth=.8)
    ax.set(title="20251029：27个档案cross9栈（LiDAR投影参考）", xlabel="1 / 参考深度（m⁻¹）", ylabel="D（px/角步）")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_full(full: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False,
                         "font.size": 9, "axes.edgecolor": "#8a8984", "xtick.color": "#52514e", "ytick.color": "#52514e"})
    blue, orange, aqua = "#2a78d6", "#eb6834", "#1baf7a"
    inv = 1 / np.array(full["laser_m"])
    z0 = full["split_zero_plane_m"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), facecolor="#fcfcfb")
    for ax in axes:
        ax.set_facecolor("#fcfcfb"); ax.grid(color="#e7e6e2", linewidth=.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axvline(1 / z0, color="#8a8984", linewidth=.8, linestyle=":")
    series = [("edge_D", blue, "o", "圆边拟合"), ("centroid_flat_D", orange, "s", "强度质心（白场平场）"),
              ("centroid_raw_gaincorr_D", aqua, "^", "强度质心（视角比值增益修正）")]
    for key, color, marker, label in series:
        d = np.array(full["point_medians"][key])
        f = full["fits"][key]
        axes[0].scatter(inv, d, s=34, color=color, marker=marker, edgecolor="#fcfcfb", linewidth=1.2, zorder=3,
                        label=f"{label}：前 {f['front']['A']:.1f} / 后 {f['behind']['A']:.1f} px·m")
        for side, sel in [("front", inv > 1 / z0), ("behind", inv < 1 / z0)]:
            xs = np.linspace(inv[sel].min(), inv[sel].max(), 20)
            axes[0].plot(xs, f[side]["A"] * xs + f[side]["C"], color=color, linewidth=1.5, zorder=2)
        a = f["all"]
        order = np.argsort(inv)
        axes[1].plot(inv[order], (d - (a["A"] * inv + a["C"]))[order], marker=marker, color=color, linewidth=1.5,
                     markersize=5, label=label)
    axes[0].axhline(0, color="#8a8984", linewidth=.8)
    axes[0].set(title="1019全部21点（每点5帧中位）：两侧分别拟合", xlabel="1 / 激光距离（m⁻¹）", ylabel="D（px/角步）")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    axes[1].axhline(0, color="#8a8984", linewidth=.8)
    axes[1].set(title="对单条 D = A/Z + C 的残差（虚线为圆边零视差面）", xlabel="1 / 激光距离（m⁻¹）", ylabel="残差（px/角步）")
    axes[1].legend(frameon=False, fontsize=8, loc="upper center")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("runs/20261021_circle_centroid_p1"))
    ap.add_argument("--plot-only", action="store_true", help="Redraw the figure from the saved p1_results.json")
    ap.add_argument("--full-1019", type=Path, default=None,
                    help="Directory with the 105 P16 view stacks; runs both sides of the zero-disparity plane")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.full_1019:
        full = run_1019_full(args.full_1019)
        (args.out / "p1_full_1019.json").write_text(json.dumps(full, indent=2, allow_nan=False), encoding="utf-8")
        plot_full(full, args.out / "p1_both_sides.png")
        print(json.dumps(full["fits"], indent=1))
        return
    if args.plot_only:
        plot_results(json.loads((args.out / "p1_results.json").read_text(encoding="utf-8")),
                     args.out / "p1_centroid_vs_edge.png")
        return
    cv2.setNumThreads(4)

    synth = run_synthetic()
    rows19, laser, stored = run_1019()
    rows29, failures29 = run_1029()

    keys19 = ["edge_D"] + [f"centroid_{k}_D" for k in CENTROID_VARIANTS] + ["centroid_raw_gaincorr_D", "centroid_flat_gaincorr_D"]
    inv = np.array([1 / r["laser_m"] for r in rows19])
    fits19 = {k: fit_sides(inv, np.array([r[k] for r in rows19]), z0=1e9) for k in keys19}
    all_points = sorted(laser)
    edge_all = np.median(stored, axis=1)
    fits19["edge_D_all21_reference"] = fit_sides(np.array([1 / laser[p] for p in all_points]), edge_all)
    fits19["edge_D_same_local_points_5frame_median"] = fit_sides(
        inv, np.array([edge_all[r["point"] - 1] for r in rows19]), z0=1e9)

    z29 = np.array([r["Z_reference"] for r in rows29])
    edge29 = np.array([r["edge_D"] for r in rows29])
    z0_edge = fit_sides(1 / z29, edge29)["all"]["Z0"]
    keys29 = ["edge_D", "centroid_saved_D", "centroid_saved_plane_D", "ECC_D"]
    fits29 = {k: fit_sides(1 / z29, np.array([r[k] for r in rows29]), z0=z0_edge) for k in keys29}
    gain29 = {}
    for k in keys29[1:]:
        y = np.array([r[k] for r in rows29])
        a, b = np.polyfit(edge29, y, 1)
        gain29[k] = dict(slope_vs_edge=float(a), intercept=float(b))
    gain19 = {}
    e19 = np.array([r["edge_D"] for r in rows19])
    for k in keys19[1:]:
        a, b = np.polyfit(e19, np.array([r[k] for r in rows19]), 1)
        gain19[k] = dict(slope_vs_edge=float(a), intercept=float(b))

    result = dict(
        purpose="P1 of docs/calibration/imaging_framework.md: does an intensity-centroid observer share the circle-edge kink?",
        centroid_definition=dict(window_radius_over_inner_radius=WINDOW, background_annulus=list(RING),
                                 window="fixed for all nine views, centred on the centre-view edge-fit circle"),
        disparity_definition="D = -sum((xy - xy_center) . (du, dv)) / sum(du^2 + dv^2), px per angular step",
        synthetic=synth,
        data_1019=dict(rows=rows19, fits=fits19, centroid_vs_edge=gain19,
                       note="Only these five points are available on this machine; all lie in front of the zero-disparity plane."),
        data_1029=dict(rows=rows29, failures=failures29, fits=fits29, centroid_vs_edge=gain29,
                       note="Archived chosenviews stacks as saved ([0,1]); reference is projected LiDAR depth."),
        centroid_variants={k: dict(stack=v[0], window=v[1], annulus=list(v[2]), plane=v[3])
                           for k, v in CENTROID_VARIANTS.items()},
    )
    (args.out / "p1_results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps(dict(fits19=fits19, gain19=gain19, fits29=fits29, gain29=gain29), indent=1))


if __name__ == "__main__":
    main()
