import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "runs/mer3_7x7_20261110/fnumber_blur_growth"
OUT = ROOT / "runs/mer3_7x7_20261110/review_kimi/fnumber_audit.json"


def fit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    good = np.isfinite(x) & np.isfinite(y) & (y > 0)
    x, y = x[good], y[good]
    result = least_squares(
        lambda p: np.hypot(p[0], p[1] * (x - p[2])) - y,
        [2.5, 14.0, 0.05],
    )
    return {
        "n": len(x),
        "b0_px": abs(float(result.x[0])),
        "k_px_m": abs(float(result.x[1])),
        "x0_inv_m": float(result.x[2]),
        "rms_px": float(np.sqrt(np.mean(result.fun**2))),
    }


def fixed_shape_side_fit(x, y, full):
    x, y = np.asarray(x, float), np.asarray(y, float)
    side = x >= full["x0_inv_m"]
    answer = {}
    for name, selected in [("negative", ~side), ("positive", side)]:
        good = selected & np.isfinite(x) & np.isfinite(y) & (y > 0)
        xx, yy = x[good], y[good]
        result = least_squares(
            lambda p: np.hypot(full["b0_px"], p[0] * (xx - full["x0_inv_m"])) - yy,
            [full["k_px_m"]],
        )
        answer[name] = {"n": len(xx), "k_px_m": abs(float(result.x[0])),
                        "rms_px": float(np.sqrt(np.mean(result.fun**2)))}
    return answer


def loo(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    values = []
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        values.append(fit(x[keep], y[keep])["k_px_m"])
    return {"min": min(values), "median": float(np.median(values)), "max": max(values),
            "values": values}


source = json.loads((SRC / "fnumber.json").read_text(encoding="utf-8"))
percell = json.loads((SRC / "percell_fits.json").read_text(encoding="utf-8"))
a = source["synthetic"]["rise_per_diameter"]
result = {"synthetic_rise_per_diameter": a, "sets": {}}
for key, data in source["sets"].items():
    x = np.asarray(data["inv_z_minus_inv_z0"], float)
    y = np.asarray([v.get("full49", np.nan) for v in data["rise_px"]], float)
    full = fit(x, y)
    pc = np.load(SRC / f"percell_{key}.npz")
    cell = fit(pc["x"], pc["y"])
    result["sets"][key] = {
        "full49_refit": full,
        "full49_fixed_shape_side_fits": fixed_shape_side_fit(x, y, full),
        "full49_leave_one_board_out_k": loo(x, y),
        "percell_refit": cell,
        "percell_fixed_shape_side_fits": fixed_shape_side_fit(pc["x"], pc["y"], cell),
    }

for method in ["full49_refit", "percell_refit"]:
    new = result["sets"]["n10"][method]
    old = result["sets"]["o12"][method]
    fx_new = source["sets"]["n10"]["fx_px"]
    fx_old = source["sets"]["o12"]["fx_px"]
    d_new = new["k_px_m"] / (a * fx_new) * 1000
    d_old = old["k_px_m"] / (a * fx_old) * 1000
    result[method] = {
        "k_change_new_over_old": new["k_px_m"] / old["k_px_m"],
        "relative_F_without_fx_correction": 1.4 * old["k_px_m"] / new["k_px_m"],
        "relative_F_with_k_over_fx": 1.4 * (old["k_px_m"] / fx_old) / (new["k_px_m"] / fx_new),
        "absolute_D_new_mm": d_new,
        "absolute_D_old_mm": d_old,
        "absolute_F_new_25mm": 25 / d_new,
        "absolute_F_old_25mm": 25 / d_old,
        "new_F_if_old_absolute_is_calibrated_to_F1.4": (25 / d_new) * 1.4 / (25 / d_old),
        "stop_difference_new_vs_F1.4": 2 * np.log2((25 / d_new) / 1.4),
    }

OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in result.items() if k != "sets"}, indent=2))
for key, value in result["sets"].items():
    print(key, "full", value["full49_refit"], "sides", value["full49_fixed_shape_side_fits"])
    print(key, "percell", value["percell_refit"], "sides", value["percell_fixed_shape_side_fits"])
    loo_stats = value["full49_leave_one_board_out_k"]
    print(key, "LOO k min/median/max", loo_stats["min"], loo_stats["median"], loo_stats["max"])
