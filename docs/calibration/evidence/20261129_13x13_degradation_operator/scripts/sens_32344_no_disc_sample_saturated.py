"""focus_32344 at 100 m: the strict sample (frozen edge_sat = disc_sat = 0) restricted to the stations with no
saturated decoded sample on the target disc (n_sat_target = 0). Recomputed from the per-station rows of
validate_100m_strict.json; no rendering.

Usage: python sens_32344_no_disc_sample_saturated.py <run dir>
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, "scripts/tools")
import calibrate_13x13_degradation_operator as op

O = pathlib.Path(sys.argv[1])
J = json.load(open(O / "validate_100m_strict.json"))
G = json.load(open(O / "gauge_reference.json"))["fits"]
d = J["datasets"]["focus_32344"]
out = {}
for n, rows in d["stations"].items():
    sub = [r for r in rows if r["n_sat_target"] == 0]
    z, D = np.array([r["z_m"] for r in sub]), np.array([r["D_hat"] for r in sub])
    X = np.stack([1 / z, np.ones_like(z)], 1)
    beta = np.linalg.lstsq(X, D, rcond=None)[0]
    e = D - X @ beta
    se = float(np.sqrt(e @ e / (len(z) - 2) * np.linalg.inv(X.T @ X)[0, 0]))
    k = G[pathlib.Path(J["fit_jsons"][n]).stem[len("fit_"):]]["D_scale_to_reference"]["validate"]
    loso, ng = op.leave_one_group_out_z_rms(z, D)
    out[n] = {"n_stations": len(sub), "z_range_m": [float(z.min()), float(z.max())], "prof_rms": float(np.sqrt(np.mean([r["prof_rms"] ** 2 for r in sub]))),
              "A_px_m": float(beta[0]), "D_scale_to_reference": k, "A_px_m_reference_scale": float(beta[0] * k), "A_formal_se_px_m": se,
              "leave_one_stop_out_z_rms_m": float(loso), "n_stops": int(ng)}
    print(f"{n:14s} n {len(sub)} z {z.min():.1f}-{z.max():.1f} prof_rms {out[n]['prof_rms']:.5f} A (reference scale) {beta[0] * k:.2f} +- {se * k:.2f} leave-one-stop-out z rms {loso:.2f} m")
excluded = [{"id": r["id"], "n_sat_target": r["n_sat_target"], "n_pix_band": r["n_pix_band"]} for r in d["stations"]["P1"] if r["n_sat_target"] > 0]
json.dump({"note": __doc__.split("\n\n")[0], "excluded": excluded, "summary": out}, open(O / "validate_32344_no_disc_sample_saturated.json", "w"), indent=1)
