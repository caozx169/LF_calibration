"""How much do the held-out profile residual and the white-field comparison depend on the Monte Carlo ray set?

For each fit JSON (frozen parameters) and each ray set: the fitted focus-to-disparity map and c_sa are
converted to the pupil scale of that ray set (op.fit_params), the target profile is re-solved on the 16 even
focus steps with the disparity from the map, and the 15 odd steps are scored (free disparity per station). White: model / measured - 1 with the mean
of the central 3 x 3 views as reference.

Usage: python check_nrays.py <run dir> <comma separated fit names without the fit_ prefix>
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
st_all = sorted([s for s in meta["stations"] if s["dataset"] == "scan30m_200mm" and s.get("is_unique_31")], key=lambda s: s["focus_pos"])
packed = [op.pack_station(s, cache, meta, masters, geom, cross, 0.3726) for s in st_all]
for p in packed:
    p["device"] = dev
train, test = packed[0::2], packed[1::2]

st = [s for s in meta["stations"] if s["id"] == "s17_core_f32570"][0]
my0, _, mx0, _ = [int(v) for v in masters["master_box_yx"].tolist()]
ry0, ry1, rx0, rx1 = st["raw_box_yx"]
wm = masters["white_200mm"][ry0 - my0 : ry1 - my0, rx0 - mx0 : rx1 - mx0]
dec = geom.decode_remap2d_views(wm, wm, np.zeros_like(wm), np.zeros_like(wm), st["raw_box_yx"], st["ml_box_yx"], max_r_view=6.05)
views = np.array(dec["views"])
grid = np.full((13, 13), np.nan)
grid[views[:, 0] + 6, views[:, 1] + 6] = dec["wv"].mean(axis=(1, 2))
grid = grid / grid[5:8, 5:8].mean()
ring = np.hypot(*np.mgrid[-6:7, -6:7])
okw = np.isfinite(grid)
rings = ((-1.0, 3.5), (3.5, 4.5), (4.5, 6.05))

fitter = None
for n_rays, seed in [(600_000, 42), (600_000, 7), (2_400_000, 42), (9_600_000, 42), (9_600_000, 7)]:
    crn = core.GPUCommonRandomRays(n_rays, geom.pix_um, dev, seed=seed)
    if fitter is None:
        fitter = op.ProfileFitter(packed, crn, cross, 0.18, float(tb["alpha_border_w_over_rin"]))
    fitter.crn = crn
    for n in names:
        J = json.load(open(O / f"fit_{n}.json"))
        P = op.fit_params(J, crn)  # focus-to-disparity map and c_sa converted to this ray set's pupil scale
        fitter.coef = np.array(J["target_profile_coef"])
        fitter.update_target_profile(P, train)
        rows = fitter.evaluate(P, test, free_D=True)["stations"]
        circ = float(np.sqrt(np.mean([r["circ_prof_rms_r0_4p5"] ** 2 for r in rows])))
        crs = float(np.sqrt(np.mean([r["cross_prof_rms_r0_4p5"] ** 2 for r in rows])))
        g = fitter.white_model(op.trace_rays_ext(crn, P))
        wr = [round(float(np.sqrt(np.mean((g[okw & (ring > lo) & (ring <= hi)] / grid[okw & (ring > lo) & (ring <= hi)] - 1) ** 2))), 4) for lo, hi in rings]
        print(f"rays {n_rays:>9d} seed {seed:2d} {n:28s} held-out circ prof_rms {circ:.5f}  cross {crs:.5f} | white model/measured-1 rms by ring {wr}", flush=True)
