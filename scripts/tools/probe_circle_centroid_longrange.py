"""Distance extrapolation of the centroid observer on the 2026-10-20 13x13 circle data.

Fit D = A/Z + C (and D = A/Z + C + B*(x/716 - 0.5)) on group medians of groups
01-21 only, then predict groups 22-24 (near, 19.5-20.7 m) and 26-45 (29-58 m),
none of which enter the fit.  Observers: background-subtracted intensity centroid
(white flat field, and the independent view-ratio gain correction), circle-edge
fit, and the archived V5 mean4 results with their own 01-21 calibrations.

The circle-edge fit is seeded with the archived per-frame circle positions and
must reproduce the archived circle disparity; this ties every centroid frame to
the same detection as the earlier analyses.  Read-only on all sources.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_20261019_circle_disparity import build_sampling_maps, extract_views, read_mono8
from probe_circle_centroid_p1 import observe

RUN = Path("runs/20261020_recalibration")
RAW = RUN / "source_raw"
OBSERVERS = {"centroid_flat_D": "强度质心（白场平场）", "centroid_raw_gaincorr_D": "强度质心（视角比值增益修正）",
             "edge_D": "圆边拟合"}
FIT_KEYS = list(OBSERVERS) + ["centroid_rawcorr_whitekappa_D"]
X_SCALE = 716.0


def archived_frames():
    near = json.loads((RUN / "long_range_26_45/calibration_observations_newwhite.json").read_text(encoding="utf-8"))
    labels = json.loads((RUN / "labels.json").read_text(encoding="utf-8"))["used"]
    frames = []
    for r in near["rows"]:
        frames.append(dict(group=f"{int(r['point']):02d}", name=Path(r["source"]).name, seed=r["circle_full_xy_radius"],
                           stored_edge_D=float(r["circle_disparity"]), reference_m=float(labels[str(int(r["point"]))]),
                           reference_kind="laser_direct", anchor=f"{int(r['point']):02d}"))
    far = json.loads((RUN / "long_range_26_45/frames.json").read_text(encoding="utf-8"))
    for r in far:
        seed = json.loads(r["target_full_xy_radius"]) if isinstance(r["target_full_xy_radius"], str) else r["target_full_xy_radius"]
        frames.append(dict(group=f"{int(r['group']):02d}", name=Path(r["raw"]).name, seed=seed,
                           stored_edge_D=float(r["circle_disparity"]), reference_m=float(r["reference_m"]),
                           reference_kind=r["reference_kind"], anchor=f"{int(r['anchor_group']):02d}",
                           v5_plain_m=float(r["model_plain_depth_m"]), v5_x_m=float(r["model_x_depth_m"])))
    return frames


def measure(frames, cache: Path, partial: bool = False):
    """Per-frame observers; results are cached as JSON lines so an interrupted or partial run resumes."""
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            r = json.loads(line); done[(r["group"], r["name"])] = r
    centers = np.load(RUN / "white/centers_ideal_yx.npy")
    maps_x, maps_y, _, _ = build_sampling_maps(centers)
    white_views = extract_views(np.load(RAW / "white_mean.npy").astype(np.float32), maps_x, maps_y)
    rows = []
    for f in frames:
        if (f["group"], f["name"]) in done:
            rows.append(done[(f["group"], f["name"])]); continue
        path = RAW / f["group"] / f["name"]
        if not path.exists() or path.stat().st_size != 65408000:
            if partial:
                continue
            raise FileNotFoundError(path)
        views = extract_views(read_mono8(path), maps_x, maps_y)
        obs = observe(views, flat=white_views, seed=f["seed"])
        row = dict(f, **{k: v for k, v in obs.items() if k.endswith("_D") or k in ("center_xy", "radius")})
        row["edge_reproduction_error"] = row["edge_D"] - f["stored_edge_D"]
        rows.append(row)
        with cache.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f["group"], f["name"][-30:-18], "ref %.3f  edge %.4f (stored %.4f)  centroid %.4f" % (
            f["reference_m"], obs["edge_D"], f["stored_edge_D"], obs["centroid_flat_D"]), flush=True)
    return rows


def add_white_kappa(table):
    """Empirical field normalisation of the centroid disparity by white corner brightness.

    f = corner brightness / pupil mean of the 1020 white over the 40x40 lenslets centred
    on each target; D / s with s = (1 - f) / mean_train(1 - f). The premise it was built
    on (kappa = 1 - f, corner light carrying no angle) is retired: docs/calibration/errata.md
    ER-01. Kept only so the archived P11 row can be reproduced; do not use it as a model.
    """
    from analyze_13x13_white_mixing import metrics, pool
    centers = np.load(RUN / "white/centers_ideal_yx.npy")
    white = np.load(RAW / "white_mean.npy").astype(np.float32)
    for t in table:
        col = int(round((t["x_norm"] + .5) * X_SCALE))
        row = int(round(t["y_px"]))
        t["white_corner_over_pupil"] = metrics(pool(white, centers, np.arange(row - 20, row + 20), np.arange(col - 20, col + 20)))["corner_over_pupil"]
    mean_sel = np.mean([1 - t["white_corner_over_pupil"] for t in table if 1 <= int(t["group"]) <= 21])
    for t in table:
        t["kappa_scale"] = (1 - t["white_corner_over_pupil"]) / mean_sel
        t["centroid_rawcorr_whitekappa_D"] = t["centroid_raw_gaincorr_D"] / t["kappa_scale"]
    return table


def group_table(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    table = []
    for g, rs in sorted(groups.items()):
        t = dict(group=g, n=len(rs), reference_m=rs[0]["reference_m"], reference_kind=rs[0]["reference_kind"],
                 anchor=rs[0]["anchor"], x_norm=float(np.median([r["center_xy"][0] for r in rs])) / X_SCALE - .5,
                 y_px=float(np.median([r["center_xy"][1] for r in rs])),
                 radius_px=float(np.median([r["radius"] for r in rs])),
                 max_edge_reproduction_error=float(max(abs(r["edge_reproduction_error"]) for r in rs)))
        for k in OBSERVERS:
            t[k] = float(np.median([r[k] for r in rs]))
            t[k + "_frame_std"] = float(np.std([r[k] for r in rs], ddof=1))
        if "v5_plain_m" in rs[0]:
            t["v5_plain_m"] = float(np.median([r["v5_plain_m"] for r in rs]))
            t["v5_x_m"] = float(np.median([r["v5_x_m"] for r in rs]))
        table.append(t)
    return table


def fit(table, key, lateral):
    train = [t for t in table if 1 <= int(t["group"]) <= 21]
    z = np.array([t["reference_m"] for t in train]); d = np.array([t[key] for t in train])
    cols = [1 / z, np.ones_like(z)] + ([np.array([t["x_norm"] for t in train])] if lateral else [])
    X = np.column_stack(cols)
    coef = np.linalg.lstsq(X, d, rcond=None)[0]
    res = d - X @ coef
    return dict(A=float(coef[0]), C=float(coef[1]), B=float(coef[2]) if lateral else 0.0,
                train_rms_px=float(np.sqrt(np.mean(res ** 2))))


def predict(t, key, c):
    denom = t[key] - c["C"] - c["B"] * t["x_norm"]
    return float(c["A"] / denom) if denom > 0 else None


def evaluate(table):
    out = {}
    for key in FIT_KEYS:
        for lateral in (False, True):
            c = fit(table, key, lateral)
            preds = []
            for t in table:
                z = predict(t, key, c)
                preds.append(dict(group=t["group"], reference_m=t["reference_m"], kind=t["reference_kind"],
                                  anchor=t["anchor"], predicted_m=z,
                                  error_m=None if z is None else z - t["reference_m"],
                                  inverse_depth_error=None if z is None else 1 / z - 1 / t["reference_m"]))
            out[f"{key}|{'x' if lateral else 'plain'}"] = dict(coefficients=c, predictions=preds)
    # V5 with its own archived 01-21 calibrations (old white, mean4)
    for name, field in [("v5_mean4|plain", "v5_plain_m"), ("v5_mean4|x", "v5_x_m")]:
        preds = []
        for t in table:
            if field not in t:
                continue
            z = t[field]
            ok = z is not None and z > 0
            preds.append(dict(group=t["group"], reference_m=t["reference_m"], kind=t["reference_kind"], anchor=t["anchor"],
                              predicted_m=z if ok else None, error_m=(z - t["reference_m"]) if ok else None,
                              inverse_depth_error=(1 / z - 1 / t["reference_m"]) if ok else None))
        out[name] = dict(coefficients="archived calibration_results.json old/adapted/mean4", predictions=preds)
    return out


def summarize(results):
    summary = {}
    for name, r in results.items():
        p = {x["group"]: x for x in r["predictions"]}
        def stats(groups):
            errs = [p[g]["error_m"] for g in groups if g in p]
            valid = [e for e in errs if e is not None]
            inv = [p[g]["inverse_depth_error"] for g in groups if g in p and p[g]["inverse_depth_error"] is not None]
            return dict(n=len(errs), valid=len(valid),
                        mae_m=float(np.mean(np.abs(valid))) if valid else None,
                        max_abs_m=float(np.max(np.abs(valid))) if valid else None,
                        mean_abs_inverse_depth_error=float(np.mean(np.abs(inv))) if inv else None,
                        errors_m={g: p[g]["error_m"] for g in groups if g in p})
        far_direct = ["26", "29", "32", "35", "38", "41"]
        lateral_spread = {}
        for anchor in ["26", "29", "32", "35", "38", "41", "43"]:
            zs = [x["predicted_m"] for x in r["predictions"] if x["anchor"] == anchor]
            lateral_spread[anchor] = None if any(z is None for z in zs) or len(zs) < 2 else float(max(zs) - min(zs))
        summary[name] = dict(near_test_22_24=stats(["22", "23", "24"]), far_direct=stats(far_direct),
                             tile_43=stats(["43"]), lateral_spread_m=lateral_spread)
    return summary


def lateral_slopes(table):
    """dD/dx_norm among groups sharing an anchor distance (target shifted along one floor seam)."""
    out = {}
    for key in FIT_KEYS:
        slopes = {}
        for anchor in ["26", "29", "32", "35", "38", "41", "43"]:
            g = [t for t in table if t["anchor"] == anchor]
            if len(g) >= 2:
                x = np.array([t["x_norm"] for t in g]); d = np.array([t[key] for t in g])
                slopes[anchor] = float(np.polyfit(x, d, 1)[0])
        out[key] = slopes
    return out


def _unused():
    summary = {}
    return summary


def plot(result: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False,
                         "font.size": 9, "axes.edgecolor": "#8a8984", "xtick.color": "#52514e", "ytick.color": "#52514e"})
    series = [("centroid_raw_gaincorr_D|plain", "#eb6834", "s", "强度质心（场景内增益修正）"),
              ("edge_D|plain", "#2a78d6", "o", "圆边拟合"),
              ("v5_mean4|x", "#1baf7a", "^", "V5 mean4＋横向项（部署）")]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), facecolor="#fcfcfb",
                             gridspec_kw=dict(width_ratios=[1.15, 1.15, 1]))
    for ax in axes:
        ax.set_facecolor("#fcfcfb"); ax.grid(color="#e7e6e2", linewidth=.6)
        ax.spines[["top", "right"]].set_visible(False)
    direct = ["22", "23", "24", "26", "29", "32", "35", "38", "41", "43"]
    ymax = 90
    ax = axes[0]
    ax.plot([0, 65], [0, 65], color="#b9b8b2", linestyle="--", linewidth=1)
    ax.axvspan(16.5, 28.6, color="#efeeea", zorder=0)
    ax.text(22.5, 12, "01–21拟合范围", ha="center", color="#52514e", fontsize=8)
    for i, (name, color, marker, label) in enumerate(series):
        p = {x["group"]: x for x in result["results"][name]["predictions"]}
        zs = [(p[g]["reference_m"], p[g]["predicted_m"]) for g in direct if g in p]
        x = [a for a, b in zs]
        y = [min(b, ymax - 2) if b is not None else ymax - 2 for a, b in zs]
        ax.plot(x, y, marker=marker, color=color, linewidth=1.5, markersize=6, label=label)
        for a, b in zs:
            if b is None or b > ymax - 2:
                ax.annotate(("发散" if b is None else f"{b:.0f} m"), (a, ymax - 2), textcoords="offset points",
                            xytext=(-30 if a > 55 else 5, -12 - 11 * i), color=color, fontsize=8)
    ax.set(xlim=(15, 62), ylim=(10, ymax), xlabel="激光参考距离（m；58.1 m为地砖估计）", ylabel="预测距离（m）",
           title="未参与拟合的直测组：预测 vs 参考")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax = axes[1]
    for name, color, marker, label in series:
        p = {x["group"]: x for x in result["results"][name]["predictions"]}
        pts = [(p[g]["reference_m"], p[g]["inverse_depth_error"]) for g in direct if g in p and p[g]["inverse_depth_error"] is not None]
        ax.plot([a for a, b in pts], [b * 1e3 for a, b in pts], marker=marker, color=color, linewidth=1.5, markersize=6, label=label)
    ax.axhline(0, color="#8a8984", linewidth=.8)
    ax.axhspan(-.5, .5, color="#efeeea", zorder=0)
    ax.text(18, -18.5, "灰带：±0.5×10⁻³ m⁻¹（20 m处0.2 m）", ha="left", color="#52514e", fontsize=8)
    ax.set(xlabel="激光参考距离（m）", ylabel="逆深度误差 1/Z预测 − 1/Z参考（10⁻³ m⁻¹）",
           title="外推误差按逆深度记账")
    ax = axes[2]
    anchors = ["26", "29", "32", "35", "38", "41", "43"]
    w = .26
    for i, (name, color, marker, label) in enumerate(series):
        s = result["summary"][name]["lateral_spread_m"]
        vals = [s[a] if s[a] is not None else np.nan for a in anchors]
        ax.bar(np.arange(len(anchors)) + (i - 1) * w, vals, width=w - .03, color=color, label=label)
    ax.set_yscale("log")
    ax.set_xticks(range(len(anchors)), ["26.8", "29.7", "32.1", "38.1", "44.1", "47.3", "≈58"])
    ax.set(xlabel="锚点距离（m）", ylabel="同一锚点横移各组的预测极差（m，对数）", title="横移一致性（相机不动、靶标沿砖缝横移）")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("runs/20261021_circle_centroid_longrange"))
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--partial", action="store_true", help="Measure frames already on disk, then stop")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        plot(json.loads((args.out / "longrange_results.json").read_text(encoding="utf-8")), args.out / "longrange.png")
        return
    rows = measure(archived_frames(), args.out / "frames_cache.jsonl", args.partial)
    if args.partial:
        print("partial:", len(rows), "frames measured")
        return
    table = add_white_kappa(group_table(rows))
    results = evaluate(table)
    summary = summarize(results)
    slopes = lateral_slopes(table)
    print("lateral dD/dx_norm:", json.dumps(slopes, indent=0))
    result = dict(
        purpose="Centroid vs edge vs V5: fit on 2026-10-20 groups 01-21, extrapolate to 22-24 and 26-45",
        protocol="Group medians (3 frames for 01-24, 5 for 26-45). Fit only 01-21. Direct laser groups 26/29/32/35/38/41; "
                 "43 is a tile-count estimate (~58.1 m); other 26-45 groups are lateral shifts sharing an anchor distance.",
        frames=rows, groups=table, results=results, summary=summary, lateral_dD_dx_norm=slopes,
        white_flat_note="The 2026-10-20 white leaves view-dependent gain gradients in the scene (see white_vs_scene_gain.json); "
                        "the in-scene view-ratio correction is the primary centroid variant here.")
    (args.out / "longrange_results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    plot(result, args.out / "longrange.png")
    for name, s in summary.items():
        print(name, "near MAE", s["near_test_22_24"]["mae_m"], "| far direct", s["far_direct"]["valid"], "/",
              s["far_direct"]["n"], "MAE", s["far_direct"]["mae_m"], "max", s["far_direct"]["max_abs_m"],
              "| 43", s["tile_43"]["errors_m"], "| spread", s["lateral_spread_m"])


if __name__ == "__main__":
    main()
