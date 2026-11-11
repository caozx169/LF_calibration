import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/mer3_7x7_20261110"
with np.load(RUN / "decoded_remap_qa/frame_003/gray_views_linear.npz") as z:
    gray = z["gray"]


def crossings(profile):
    profile = np.asarray(profile, float)
    answer = []
    for sign in [-1, 1]:
        u = np.arange(4) * sign
        p = profile[3 + u] if sign == 1 else profile[3 + u]
        for j in range(3):
            if (p[j] - 0.5) * (p[j + 1] - 0.5) <= 0 and p[j] != p[j + 1]:
                answer.append(abs(u[j] + (p[j] - 0.5) / (p[j] - p[j + 1]) * (u[j + 1] - u[j])))
                break
    return answer


def summarize(profile, pedestal=0):
    p = np.asarray(profile, float) - pedestal
    p /= p[3]
    sides = crossings(p)
    fwhm = sum(sides) if len(sides) == 2 else None
    u = np.arange(-3, 4)

    def residual(q):
        amplitude, sigma, mu = q
        return amplitude * np.exp(-0.5 * ((u - mu) / sigma) ** 2) - p

    fit = least_squares(residual, [1, 1.8, 0], bounds=([0, 0.1, -1], [2, 10, 1]))
    return {"profile_after_pedestal_and_center_norm": p.tolist(),
            "half_crossings_abs_u": sides,
            "linear_fwhm_px": fwhm,
            "gaussian_fit_fwhm_px": float(2.3548200450309493 * abs(fit.x[1])),
            "gaussian_fit_sigma_mu_rms": [float(abs(fit.x[1])), float(fit.x[2]),
                                           float(np.sqrt(np.mean(fit.fun**2)))]}


regions = {
    "global": gray,
    "central_third": gray[:, 638 // 3:2 * 638 // 3, 639 // 3:2 * 639 // 3],
    "central_100x100_lenslets": gray[:, 269:369, 269:369],
    "central_200x200_lenslets": gray[:, 219:419, 219:419],
}
result = {}
for name, block in regions.items():
    W = block.mean(axis=(1, 2)).reshape(7, 7)
    W /= W[3, 3]
    result[name] = {
        "horizontal_profile": W[3].tolist(),
        "vertical_profile": W[:, 3].tolist(),
        "horizontal_no_pedestal": summarize(W[3]),
        "horizontal_pedestal_0.27": summarize(W[3], 0.27),
        "vertical_no_pedestal": summarize(W[:, 3]),
        "vertical_pedestal_0.27": summarize(W[:, 3], 0.27),
    }
    print(name, "horizontal", np.round(W[3], 4))
    for ped in ["horizontal_no_pedestal", "horizontal_pedestal_0.27"]:
        print(" ", ped, result[name][ped]["linear_fwhm_px"],
              "Gaussian", result[name][ped]["gaussian_fit_fwhm_px"])

out = RUN / "review_kimi/white_fwhm_audit.json"
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
