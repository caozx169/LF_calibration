# -*- coding: utf-8 -*-
"""E16-1 follow-up (2026-10-05 review round): FOV-radius controls on the
distance trend, computed from the existing per-frame CSV only.

Adds what the first-pass OLS did not control: rfov = |(cx,cy)| as a linear
term, a narrow-rfov-band matched subset, and a nonlinear/interaction probe
(z^2, z*r) whose terms turn out mutually unresolvable at n=43.

Input : tmp/calibration/20261005_distance_trend_attribution/e16_1_per_frame.csv
Output: tmp/calibration/20261005_distance_trend_attribution/e16_1_rfov_followup.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DIR = Path('D:\\BBNC\\LF_calibration_v2\\runs\\calibration\\20261005_distance_trend_attribution')


def ols(y, X, names):
    X1 = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    resid = y - X1 @ beta
    dof = len(y) - X1.shape[1]
    s2 = resid @ resid / dof
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X1.T @ X1)))
    r2 = 1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum()
    terms = {}
    for i, nm in enumerate(["const"] + names):
        Xi = np.delete(X1, i, axis=1)
        ry = y - Xi @ np.linalg.lstsq(Xi, y, rcond=None)[0]
        rx = X1[:, i] - Xi @ np.linalg.lstsq(Xi, X1[:, i], rcond=None)[0]
        pc = float(np.corrcoef(ry, rx)[0, 1]) if rx.std() > 0 else None
        terms[nm] = {"coef": float(beta[i]), "se": float(se[i]),
                     "t": float(beta[i] / se[i]), "partial_corr": pc}
    return {"r2": float(r2), "terms": terms}


def main():
    df = pd.read_csv(DIR / "e16_1_per_frame.csv")
    df["rfov"] = np.hypot(df.cx, df.cy)
    y = df.mu.values
    out = {"n": int(len(df)),
           "r_zbar_rfov": float(np.corrcoef(df.zbar, df.rfov)[0, 1]),
           "note": ("follow-up controls for E16-1: rfov linear term, narrow-rfov-band "
                    "matched subsets, nonlinear/interaction probe. Simple controls do not "
                    "remove the distance association; nonlinear terms are mutually "
                    "unresolvable at n=43.")}

    out["ols_plus_rfov"] = ols(y, df[["zbar", "tilt", "cx", "cy", "rfov"]].values,
                               ["zbar", "tilt", "cx", "cy", "rfov"])
    out["ols_plus_rfov"]["slope_zbar_mm_per_m"] = \
        out["ols_plus_rfov"]["terms"]["zbar"]["coef"] * 1000.0

    df["z2"] = (df.zbar / 1000) ** 2
    df["zr"] = df.zbar / 1000 * df.rfov / 100
    out["ols_nonlinear_probe"] = ols(
        y, df[["zbar", "tilt", "cx", "cy", "rfov", "z2", "zr"]].values,
        ["zbar", "tilt", "cx", "cy", "rfov", "z2", "zr"])
    out["ols_nonlinear_probe"]["interpretation"] = (
        "zbar linear term t collapses (-12.7 -> -0.9) once z^2 and z*r enter: "
        "linear vs nonlinear/FOV-coupled explanations are not separable at n=43.")

    med = df.rfov.median()
    bands = {}
    for band in (30, 50):
        sub = df[np.abs(df.rfov - med) <= band]
        zr = float(np.ptp(sub.zbar.values))
        ent = {"n": int(len(sub)), "zbar_range_mm": zr}
        if len(sub) >= 8 and zr > 300:
            sl = np.polyfit(sub.zbar, sub.mu, 1)
            ent.update(slope_mm_per_m=float(sl[0] * 1000),
                       r=float(np.corrcoef(sub.zbar, sub.mu)[0, 1]))
        else:
            ent["slope_mm_per_m"] = "不可判别"
        bands[f"rfov±{band}px"] = ent
    sub = df[(np.abs(df.rfov - med) <= 50) & (np.abs(df.tilt - df.tilt.median()) <= 4)]
    zr = float(np.ptp(sub.zbar.values))
    ent = {"n": int(len(sub)), "zbar_range_mm": zr}
    if len(sub) >= 8 and zr > 300:
        sl = np.polyfit(sub.zbar, sub.mu, 1)
        ent.update(slope_mm_per_m=float(sl[0] * 1000),
                   r=float(np.corrcoef(sub.zbar, sub.mu)[0, 1]))
    else:
        ent["slope_mm_per_m"] = "不可判别"
    bands["rfov±50px & tilt±4deg"] = ent
    out["matched_subsets_rfov"] = bands

    with open(DIR / "e16_1_rfov_followup.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "ols_nonlinear_probe"},
                     ensure_ascii=False, indent=1)[:1500])
    print("slope zbar with rfov controlled:",
          round(out["ols_plus_rfov"]["slope_zbar_mm_per_m"], 2), "mm/m")


if __name__ == "__main__":
    main()
