"""Figure: measured vs modelled azimuth-binned edge profiles on held-out focus steps for several fits.

The disparity of every station is the one of the fitted focus-to-disparity map (converted to the ray set used
here). The title shows the disparity of the last candidate in the reference pupil scale; the measured dots
are normalised with the gains and offset of the last candidate, the residual curves with each candidate's own.
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, "scripts/tools")
import calibrate_13x13_degradation_operator as op

core = op.core
OUT = pathlib.Path("runs/20261129_degradation_operator")
cands = dict(item.split("=") for item in sys.argv[1].split(","))
out_png = sys.argv[2]
ids = sys.argv[3].split(",")
qs = [-4, -2, 0, 2, 4]

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cache = pathlib.Path("runs/20261129_raw_domain_mle_100m/raw_roi_cache")
calib = json.loads(open("runs/20261129_raw_domain_mle_100m/calibration_30m_raw_and_2d.json").read())
meta, masters, geom = op.load_cache(cache)
tc, tb = calib["target_crosshair_30m"], calib["target_border_30m"]
cross = {"half_w_ratio": tc["half_w_ratio"], "half_len_ratio": tc["half_len_ratio"], "angle_rad": tc["angle_rad_s17"], "dx": tc["dx_s17_px"], "dy": tc["dy_s17_px"]}
sts = {s["id"]: s for s in meta["stations"] if s["dataset"] == "scan30m_200mm"}
packed = [op.pack_station(sts[i], cache, meta, masters, geom, cross, 0.3726) for i in ids]
for p in packed:
    p["device"] = dev
crn = core.GPUCommonRandomRays(1_500_000, geom.pix_um, dev, seed=42)
fitter = op.ProfileFitter(packed, crn, cross, 0.18, float(tb["alpha_border_w_over_rin"]))
s_c = (np.arange(op.FIT_N_S) + 0.5) * op.FIT_S_BIN_PX - op.S_BAND_PX
cls = np.arange(op.N_BIN_CLASSES * op.FIT_N_S) // op.FIT_N_S
ring_cls, par_idx = cls // 39, cls % 13
colors = ["#888888", "#d98a00", "#1f6fd6", "#c2185b", "#2e7d32"]
gfile = pathlib.Path(next(iter(cands.values()))).parent / "gauge_reference.json"
gauge = json.loads(gfile.read_text(encoding="utf-8"))["fits"] if gfile.exists() else {}

fig, ax = plt.subplots(2 * len(ids), len(qs), figsize=(3.3 * len(qs), 3.6 * len(ids)), sharex=True, gridspec_kw={"height_ratios": [2, 1] * len(ids)})
for ci, (name, path) in enumerate(cands.items()):
    fit = json.loads(open(path).read())
    P = op.fit_params(fit, crn)  # focus-to-disparity map and c_sa converted to this ray set's pupil scale
    fitter.coef = np.array(fit["target_profile_coef"])
    tr = op.trace_rays_ext(crn, P)
    gname = pathlib.Path(path).stem[len("fit_"):]
    d_to_ref = tr["p_norm_scale"] / gauge[gname]["reference"]["p_norm_scale"] if gname in gauge and not tr["pure_shift"] else 1.0
    for r, st in enumerate(packed):
        res = fitter.station_residual(tr, P, st)
        cnt = st["packs"]["circ"]["bin_count"]
        for c, q in enumerate(qs):
            m = (ring_cls <= 1) & (par_idx == q + 6)
            w = cnt[m].reshape(-1, op.FIT_N_S)
            bm = (res["bin_meas"][m].reshape(-1, op.FIT_N_S) * w).sum(0) / np.maximum(w.sum(0), 1)
            be = (res["bin_model"][m].reshape(-1, op.FIT_N_S) * w).sum(0) / np.maximum(w.sum(0), 1)
            a, b = ax[2 * r, c], ax[2 * r + 1, c]
            if ci == len(cands) - 1:
                # the measured profile depends on each candidate's gains and offset; the dots use the last candidate's
                a.plot(s_c, bm, "k.", ms=2.5, label=f"measured (photometry of: {name})")
                a.set_title(f"focus {st['focus_pos']}  D={res['D'] * d_to_ref:+.2f}  q_par={q:+d}", fontsize=8)
            a.plot(s_c, be, "-", lw=1.0, color=colors[ci % len(colors)], label=name)
            b.plot(s_c, bm - be, "-", lw=1.0, color=colors[ci % len(colors)])
            b.axhline(0, color="k", lw=0.4)
            b.set_ylim(-0.11, 0.11)
            for x in (a, b):
                x.tick_params(labelsize=6)
ax[0, 0].legend(fontsize=6, loc="lower left")
for c in range(len(qs)):
    ax[-1, c].set_xlabel("signed distance to the edge (view px)", fontsize=7)
for r in range(len(ids)):
    ax[2 * r, 0].set_ylabel("profile / contrast", fontsize=7)
    ax[2 * r + 1, 0].set_ylabel("measured - model", fontsize=7)
fig.tight_layout()
fig.savefig(out_png, dpi=110)
print("saved", out_png)
