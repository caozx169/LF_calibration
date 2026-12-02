"""Leave-one-anchor-out zero-disparity field C(x) for the 13x13 long-range test (P12).

Groups 26-45 come in anchors: one laser-measured group plus lateral shifts of the
target along the same floor seam, camera fixed.  Within an anchor the distance is
(nearly) shared, so de-meaned disparities isolate the field term c(x):

    D_i - <D>_anchor = A*[(1 + a*x_i)/Z_i - <...>] + c(x_i) - <c>_anchor

Z_i of a lateral group is the anchor laser distance scaled by target radius
(pinhole, r*Z constant to +/-0.4%).  For each held-out anchor the field is fitted
on the other anchors only; A and C0 are fitted on groups 01-21 only (with the field
applied), exactly as in P11.  The held-out anchor's groups are then predicted.

Observers: intensity centroid (in-scene gain correction), circle edge, V5 mean4.
Field models: linear c(x); quadratic c(x); linear c(x) plus slope field A(1 + a*x).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RUN = Path("runs/20261020_recalibration")
P11 = Path("runs/20261021_circle_centroid_longrange/longrange_results.json")
ANCHORS = ["26", "29", "32", "35", "38", "41", "43"]
MODELS = {"linear": dict(order=1, slope=False), "quadratic": dict(order=2, slope=False),
          "linear+slope": dict(order=1, slope=True),
          # field used only relative to the mean training position: the 01-21 curve is left as fitted
          "linear-relative": dict(order=1, slope=False, relative=True),
          "quadratic-relative": dict(order=2, slope=False, relative=True),
          # curve fitted on 01-21 plus the laser-direct groups of the training anchors (deployment-like full range)
          "fullrange-none": dict(order=0, slope=False, fullrange=True),
          "fullrange-linear": dict(order=1, slope=False, fullrange=True)}


def load_groups():
    p11 = json.loads(P11.read_text(encoding="utf-8"))
    groups = {t["group"]: dict(t) for t in p11["groups"]}
    # V5 mean4 disparities: 01-24 from the archived 01-21 calibration run, 26-45 from the long-range frames
    cal = json.loads((RUN / "calibration_results.json").read_text(encoding="utf-8"))["results"]["old/adapted/mean4/inverse2"]
    for pt in cal["points"]:
        g = f"{int(pt['point']):02d}"
        if g in groups:
            groups[g]["v5_D"] = float(pt["disparity"])
            groups[g]["v5_x_norm"] = float(pt["xy_normalized"][0]) - .5
    frames = json.loads((RUN / "long_range_26_45/frames.json").read_text(encoding="utf-8"))
    per = {}
    for f in frames:
        per.setdefault(f"{int(f['group']):02d}", []).append(float(f["model_disparity"]))
    for g, v in per.items():
        groups[g]["v5_D"] = float(np.median(v))
        groups[g]["v5_x_norm"] = groups[g]["x_norm"]
    for a in ANCHORS:
        ra, za = groups[a]["radius_px"], groups[a]["reference_m"]
        for t in groups.values():
            if t["anchor"] == a:
                t["Z_size"] = za * ra / t["radius_px"] if t["group"] != a else za
    for t in groups.values():
        t.setdefault("Z_size", t["reference_m"])
    return groups


def basis(x, order):
    return np.column_stack([x ** k for k in range(1, order + 1)])


def fit_curve(groups, key, xkey, field, extra=()):
    """A, C0 on groups 01-21 (plus optional extra groups) with the field applied: D - c(x) = A(1 + a x)/Z + C0."""
    tr = [groups[f"{i:02d}"] for i in range(1, 22)] + [groups[g] for g in extra]
    z = np.array([t["reference_m"] for t in tr]); x = np.array([t[xkey] for t in tr])
    d = np.array([t[key] for t in tr]) - field_offset(field, x)
    X = np.column_stack([(1 + field["a"] * x) / z, np.ones_like(z)])
    A, C0 = np.linalg.lstsq(X, d, rcond=None)[0]
    return float(A), float(C0)


def field_offset(field, x):
    x = np.asarray(x, float)
    return basis(x, len(field["b"])) @ np.asarray(field["b"]) if field["b"] else np.zeros_like(x)


def fit_field(groups, key, xkey, anchors, model, A):
    """Field coefficients from de-meaned within-anchor disparities of the given anchors."""
    rows, rhs = [], []
    for a in anchors:
        g = [t for t in groups.values() if t["anchor"] == a]
        if len(g) < 2:
            continue
        x = np.array([t[xkey] for t in g]); z = np.array([t["Z_size"] for t in g]); d = np.array([t[key] for t in g])
        cols = [basis(x, model["order"])]
        if model["slope"]:
            cols.append((A * x / z)[:, None])
        M = np.column_stack(cols)
        M = M - M.mean(axis=0)
        y = d - A / z
        rows.append(M); rhs.append(y - y.mean())
    M = np.vstack(rows); y = np.concatenate(rhs)
    coef = np.linalg.lstsq(M, y, rcond=None)[0]
    b = coef[:model["order"]].tolist()
    a = float(coef[model["order"]]) if model["slope"] else 0.0
    return dict(b=b, a=a)


def calibrate(groups, key, xkey, anchors, model):
    field = dict(b=[], a=0.0)
    extra = [a for a in anchors] if model.get("fullrange") else []
    A, C0 = fit_curve(groups, key, xkey, field, extra)
    if model.get("fullrange"):
        for _ in range(3):
            if model["order"]:
                field = fit_field(groups, key, xkey, anchors, model, A)
            A, C0 = fit_curve(groups, key, xkey, field, extra)
        return dict(A=A, C0=C0, **field)
    if model.get("relative"):
        # curve from 01-21 as in P11; field from anchors; offset referenced to the mean training x
        field = fit_field(groups, key, xkey, anchors, model, A)
        xbar = float(np.mean([groups[f"{i:02d}"][xkey] for i in range(1, 22)]))
        C0 = C0 - float(field_offset(field, [xbar])[0])
        return dict(A=A, C0=C0, x_ref=xbar, **field)
    for _ in range(3):  # field uses A; A uses field
        field = fit_field(groups, key, xkey, anchors, model, A)
        A, C0 = fit_curve(groups, key, xkey, field)
    return dict(A=A, C0=C0, **field)


def predict(t, key, xkey, cal):
    x = t[xkey]
    denom = t[key] - cal["C0"] - field_offset(cal, [x])[0]
    z = cal["A"] * (1 + cal["a"] * x) / denom if denom > 0 else None
    return z if z is not None and z > 0 else None


def run(groups, key, xkey, model_name):
    model = MODELS[model_name] if model_name != "none" else None
    preds = {}
    for k in ANCHORS:
        if model is None:
            A, C0 = fit_curve(groups, key, xkey, dict(b=[], a=0.0))
            cal = dict(A=A, C0=C0, b=[], a=0.0)
        else:
            cal = calibrate(groups, key, xkey, [a for a in ANCHORS if a != k], model)
        for t in groups.values():
            if t["anchor"] == k:
                z = predict(t, key, xkey, cal)
                preds[t["group"]] = dict(predicted_m=z, held_out_anchor=k, calibration=cal)
    cal_all = calibrate(groups, key, xkey, ANCHORS, model) if model else None
    for g in ("22", "23", "24"):
        t = groups[g]
        c = cal_all or dict(zip(("A", "C0"), fit_curve(groups, key, xkey, dict(b=[], a=0.0))), b=[], a=0.0)
        preds[g] = dict(predicted_m=predict(t, key, xkey, c), held_out_anchor=None, calibration=c)
    return preds, cal_all


def metrics(groups, preds):
    def err(g):
        z = preds[g]["predicted_m"]; ref = groups[g]["reference_m"]
        return None if z is None else (z - ref, 1 / z - 1 / ref)
    direct = ["26", "29", "32", "35", "38", "41"]
    e = [err(g) for g in direct]
    valid = [v for v in e if v is not None]
    spread = {}
    for a in ANCHORS:
        zs = [preds[t["group"]]["predicted_m"] for t in groups.values() if t["anchor"] == a]
        spread[a] = None if any(z is None for z in zs) else float(max(zs) - min(zs))
    near = [err(g) for g in ("22", "23", "24")]
    return dict(
        far_direct_valid=len(valid),
        far_direct_mae_m=float(np.mean([abs(v[0]) for v in valid])) if valid else None,
        far_direct_max_m=float(np.max([abs(v[0]) for v in valid])) if valid else None,
        far_direct_mean_abs_inverse=float(np.mean([abs(v[1]) for v in valid])) if valid else None,
        far_direct_errors_m={g: (None if v is None else v[0]) for g, v in zip(direct, e)},
        tile_43_error_m=None if err("43") is None else err("43")[0],
        near_22_24_mae_m=float(np.mean([abs(v[0]) for v in near if v is not None])),
        lateral_spread_m=spread,
        lateral_spread_median_m=float(np.median([v for v in spread.values() if v is not None])) if any(spread.values()) else None,
    )


def plot(out: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False,
                         "font.size": 9, "axes.edgecolor": "#8a8984", "xtick.color": "#52514e", "ytick.color": "#52514e"})
    variants = [("centroid|none", "#b9b8b2", "无场（P11）"), ("centroid|linear-relative", "#eb6834", "留一线性场，相对训练位置"),
                ("centroid|fullrange-linear", "#2a78d6", "全程标定＋留一线性场")]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), facecolor="#fcfcfb")
    for ax in axes:
        ax.set_facecolor("#fcfcfb"); ax.grid(color="#e7e6e2", linewidth=.6); ax.spines[["top", "right"]].set_visible(False)
    labels = ["26.8", "29.7", "32.1", "38.1", "44.1", "47.3", "≈58"]
    w = .26
    for i, (name, color, label) in enumerate(variants):
        m = out["results"][name]["metrics"]
        sp = [m["lateral_spread_m"][a] for a in ANCHORS]
        axes[0].bar(np.arange(7) + (i - 1) * w, sp, width=w - .03, color=color, label=label)
        err = [m["far_direct_errors_m"][g] for g in ["26", "29", "32", "35", "38", "41"]] + [m["tile_43_error_m"]]
        axes[1].bar(np.arange(7) + (i - 1) * w, err, width=w - .03, color=color, label=label)
    axes[0].set_yscale("log")
    axes[0].set_xticks(range(7), labels); axes[1].set_xticks(range(7), labels)
    axes[0].set(title="质心：同一锚点横移各组的预测极差（留出锚点）", xlabel="锚点距离（m）", ylabel="极差（m，对数）")
    axes[1].axhline(0, color="#8a8984", linewidth=.8)
    axes[1].set(title="质心：直测组预测误差（留出锚点）", xlabel="锚点距离（m；≈58为地砖估计）", ylabel="预测 − 参考（m）")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    g = out["groups"]
    ax = axes[2]
    cal = out["results"]["centroid|linear"]["calibration_all_anchors"]
    for a in ANCHORS:
        members = [t for t in g.values() if t["anchor"] == a]
        x = np.array([t["x_norm"] for t in members]); y = np.array([t["centroid_raw_gaincorr_D"] - cal["A"] / t["Z_size"] for t in members])
        ax.scatter(x, y - y.mean(), s=26, color="#eb6834", zorder=3)
    xs = np.linspace(-.36, .06, 20)
    ax.plot(xs, cal["b"][0] * (xs - xs.mean()), color="#eb6834", linewidth=1.5, label=f"27–58 m锚点内：dD/dx = {cal['b'][0]:+.2f}")
    near = [g[f"{i:02d}"] for i in range(1, 22)]
    zx = np.array([t["x_norm"] for t in near]); zz = np.array([t["reference_m"] for t in near]); zd = np.array([t["centroid_raw_gaincorr_D"] for t in near])
    coef = np.linalg.lstsq(np.c_[1 / zz, np.ones(21), zx], zd, rcond=None)[0]
    ax.plot(xs, coef[2] * (xs - xs.mean()), color="#2a78d6", linewidth=1.5, linestyle="--",
            label=f"16.5–28.5 m（01–21，与距离共拟合）：{coef[2]:+.2f}")
    ax.set(title="质心的横向场：远距离与近距离不一致", xlabel="归一化横向位置 x", ylabel="锚点内去均值的 D − A/Z（px）")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("runs/20261021_centroid_field_loao"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    groups = load_groups()
    observers = {"centroid": ("centroid_raw_gaincorr_D", "x_norm"), "edge": ("edge_D", "x_norm"), "v5_mean4": ("v5_D", "v5_x_norm")}
    results = {}
    for obs, (key, xkey) in observers.items():
        for model_name in ["none"] + list(MODELS):
            preds, cal_all = run(groups, key, xkey, model_name)
            m = metrics(groups, preds)
            results[f"{obs}|{model_name}"] = dict(metrics=m, calibration_all_anchors=cal_all,
                                                  predictions={g: dict(predicted_m=v["predicted_m"], held_out_anchor=v["held_out_anchor"])
                                                               for g, v in preds.items()})
            print(f"{obs:9s} {model_name:13s} far {m['far_direct_valid']}/6 MAE {m['far_direct_mae_m']:.2f} max {m['far_direct_max_m']:.2f} "
                  f"| 43 {m['tile_43_error_m'] if m['tile_43_error_m'] is None else round(m['tile_43_error_m'], 2)} "
                  f"| near {m['near_22_24_mae_m']:.3f} | spread median {m['lateral_spread_median_m']}", flush=True)
    out = dict(purpose="P12: leave-one-anchor-out zero-disparity field for the 13x13 long-range test",
               protocol=__doc__, groups=groups, results=results)
    (args.out / "field_loao.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    plot(out, args.out / "field_loao.png")


if __name__ == "__main__":
    main()
