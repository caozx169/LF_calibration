import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/mer3_7x7_20261110"
with np.load(RUN / "decoded_remap_qa/frame_003/gray_views_linear.npz") as z:
    gray = z["gray"]
central = gray[:, 638 // 3:2 * 638 // 3, 639 // 3:2 * 639 // 3]
targets = {}
for name, block in [("global", gray), ("central_third", central)]:
    w = block.mean(axis=(1, 2)).reshape(7, 7)
    targets[name] = w / w[3, 3]

rng = np.random.default_rng(20261110)
n = 1_500_000
ps = 2.74
p = 19.18
f = 26.85
L = 25e3
N = 1.6
r0 = np.sqrt(rng.random(n))
a = 2 * np.pi * rng.random(n)
rx = (rng.random(n) - 0.5) * p
ry = (rng.random(n) - 0.5) * p
R = L / (2 * N)
X = R * r0 * np.cos(a)
Y = R * r0 * np.sin(a)
sigmas = [0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0]
apodizations = [0.5, 0.65, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, np.inf]


def histogram(b, apodization):
    x = rx + b * ((rx - X) / L - rx / f)
    y = ry + b * ((ry - Y) / L - ry / f)
    ix = np.round(x / ps).astype(int)
    iy = np.round(y / ps).astype(int)
    mask = (np.abs(ix) <= 3) & (np.abs(iy) <= 3)
    weights = np.exp(-r0**2 / (2 * apodization**2))
    h = np.zeros((7, 7))
    np.add.at(h, (iy[mask] + 3, ix[mask] + 3), weights[mask])
    return h / h[3, 3]


def fit(target, h):
    A = np.c_[np.ones(49), h.ravel()]
    coef, _ = nnls(A, target.ravel())
    pred = (A @ coef).reshape(7, 7)
    return float(np.sqrt(np.mean((pred - target) ** 2))), coef.tolist(), pred


result = {"N": N, "L_um": L, "rays": n, "sigmas_px": sigmas,
          "apodization_definition": "weight=exp(-r_normalized^2/(2*s^2)); inf is uniform",
          "cases": []}
for b in [18.0, 26.85]:
    for ap in apodizations:
        h0 = histogram(b, ap)
        for sigma in sigmas:
            h = h0 if sigma == 0 else gaussian_filter(h0, sigma, mode="wrap")
            h /= h[3, 3]
            for target_name, target in targets.items():
                rms, coef, pred = fit(target, h)
                result["cases"].append({"b_um": b, "apodization_s": None if np.isinf(ap) else ap,
                                        "sigma_px": sigma, "target": target_name,
                                        "rms": rms, "additive_and_scale": coef,
                                        "predicted_center_row_center_normalized": (pred[3] / pred[3, 3]).tolist()})

for b in [18.0, 26.85]:
    for target_name in targets:
        subset = [r for r in result["cases"] if r["b_um"] == b and r["target"] == target_name]
        best = min(subset, key=lambda r: r["rms"])
        uniform = min((r for r in subset if r["apodization_s"] is None), key=lambda r: r["rms"])
        print("b", b, target_name, "best", {k: best[k] for k in ["apodization_s", "sigma_px", "rms", "additive_and_scale"]},
              "uniform best", {k: uniform[k] for k in ["sigma_px", "rms", "additive_and_scale"]}, flush=True)
        print(" best row", np.round(best["predicted_center_row_center_normalized"], 3), flush=True)

out = RUN / "review_kimi/gap_f_apodization_scan.json"
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
