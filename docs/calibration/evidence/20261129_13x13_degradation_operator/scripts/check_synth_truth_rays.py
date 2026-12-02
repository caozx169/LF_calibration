"""Synthetic controls: residual of the generating operator and target on the 15 held-out focus steps, scored
with (a) the ray set of the fit (6e5 rays, seed 42; this is eval_test_at_truth of the fit JSON), (b) the ray
set that generated the pixels (2.4e6 rays, seed 99) with the station disparity free, (c) the same ray set with
the generating disparity. Gains and offset are solved per station in all three.

Usage: python check_synth_truth_rays.py <run dir> <comma separated synthetic fit names without the fit_ prefix>
"""
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, "scripts/tools")
import calibrate_13x13_degradation_operator as op

core = op.core
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
O = pathlib.Path(sys.argv[1])
names = sys.argv[2].split(",")
cache = pathlib.Path("runs/20261129_raw_domain_mle_100m/raw_roi_cache")
calib = json.loads(open("runs/20261129_raw_domain_mle_100m/calibration_30m_raw_and_2d.json").read())
meta, masters, geom = op.load_cache(cache)
tc, tb = calib["target_crosshair_30m"], calib["target_border_30m"]
cross = {"half_w_ratio": tc["half_w_ratio"], "half_len_ratio": tc["half_len_ratio"], "angle_rad": tc["angle_rad_s17"], "dx": tc["dx_s17_px"], "dy": tc["dy_s17_px"]}
# same station order as run_fit, so that the simulated noise is the same realisation
st_all = sorted([s for s in meta["stations"] if s["dataset"] == "scan30m_200mm"], key=lambda s: (not s.get("is_unique_31", False), int(s["focus_pos"])))
packed = [op.pack_station(s, cache, meta, masters, geom, cross, float(calib["noise_model"]["gain_single_adu_per_e"])) for s in st_all]
for p in packed:
    p["device"] = dev
u31 = [p for p, s in zip(packed, st_all) if s.get("is_unique_31", False)]
test = u31[1::2]
crn_fit = core.GPUCommonRandomRays(600_000, geom.pix_um, dev, seed=42)
fitter = op.ProfileFitter(packed, crn_fit, cross, float(calib["models"]["R2D_P1_gap_sa"]["h_border_fit_30m"]), float(tb["alpha_border_w_over_rin"]))
fitter.anchor_knot_px = -op.S_BAND_PX


def rms(rows: list[dict], key: str) -> float:
    return float(np.sqrt(np.mean([r[key] ** 2 for r in rows])))


out = {}
for n in names:
    J = json.load(open(O / f"fit_{n}.json"))
    syn = J["synthetic"]
    truth = {"params": syn["truth_params"], "target_profile_coef": syn["truth_profile_coef"]}
    op.make_synthetic_stations(fitter, truth, int(syn["seed"]), geom.pix_um, gen_rays=int(syn["gen_rays"]))
    fitter.coef = np.array(truth["target_profile_coef"], dtype=np.float64)
    res = {"stored_eval_test_at_truth_circ": rms(syn["eval_test_at_truth"]["stations"], "circ_prof_rms_r0_4p5")}
    fitter.crn = crn_fit
    res["truth_fit_rays_free_D_circ"] = rms(fitter.evaluate(truth["params"], test, free_D=True)["stations"], "circ_prof_rms_r0_4p5")
    fitter.crn = core.GPUCommonRandomRays(int(syn["gen_rays"]), geom.pix_um, dev, seed=int(syn.get("gen_ray_seed", 99)))
    ev = fitter.evaluate(truth["params"], test, free_D=True)["stations"]
    res["truth_generating_rays_free_D_circ"] = rms(ev, "circ_prof_rms_r0_4p5")
    res["truth_generating_rays_free_D_cross_circ_photometry"] = rms(ev, "cross_prof_rms_circ_photometry_r0_4p5")
    ev = fitter.evaluate(truth["params"], test, free_D=False)["stations"]
    res["truth_generating_rays_generating_D_circ"] = rms(ev, "circ_prof_rms_r0_4p5")
    res["refit_circ"] = rms(J["eval_test_freeD"]["stations"], "circ_prof_rms_r0_4p5")
    fitter.crn = crn_fit
    out[n] = res
    print(n, {k: round(v, 5) for k, v in res.items()}, flush=True)
(O / "check_synth_truth_rays.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
