"""Forward-model the measured view LSFs (zero-disparity group and 16.5 m group) under competing MLA models."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
import sys, json, numpy as np
from ray_lsf import rays, view_samples, lsf, kappa
from esf_lsf import stack
from scipy.optimize import minimize

MODELS = {
    "T0 transparent, design focus g=f, N2.8": dict(g=116.48, N_img=2.8, t_gap=1, blur_px=.3),
    "T1 transparent, g140 N3.0 blur1.2 (white fit, no floor)": dict(g=140, N_img=3.0, t_gap=1, blur_px=1.2),
    "T2 transparent, g128 N2.8 blur1.2 floor0.16 (best white fit)": dict(g=128, N_img=2.8, t_gap=1, blur_px=1.2, floor_frac=.16),
    "O1 chrome, g140 N3.0 blur0.8 floor0.40 (white fit)": dict(g=140, N_img=3.0, t_gap=0, blur_px=.8, floor_frac=.40),
    "O2 chrome, g152 N3.2 blur1.2 floor0.11 (white fit)": dict(g=152, N_img=3.2, t_gap=0, blur_px=1.2, floor_frac=.11),
    "P10 chrome, g=f N2.8, angle-free floor (view-0 share ~0.62)": dict(g=116.48, N_img=2.8, t_gap=0, blur_px=.3, floor_frac=.67),
}
VIEWS = range(-4, 5)
data = {}
ZG = sys.argv[2].split(",") if len(sys.argv) > 2 else ["17", "18"]
NG = sys.argv[3].split(",") if len(sys.argv) > 3 else ["11"]
for tag, groups in [("zero", ZG), ("near", NG)]:
    for axis in ("x", "y"):
        mid, res, z = stack(tag, groups, axis)
        data[(tag, axis)] = (mid, res, z)
mid = data[("zero", "x")][0]
tee("lsf_compare_%s_%s_%s.log" % ("all" if not ONLY else "_".join(ONLY), "-".join(ZG), "-".join(NG)))
edges = np.r_[mid - .1, mid[-1] + .1]
win = np.abs(mid) <= 6

def predict(samples, S, sig, d0, axis):
    return {u: np.interp(mid, mid + d0, lsf(samples[u], S, edges, sig, axis=0 if axis == "x" else 1)) for u in VIEWS}

def fit(samples, tag, axis):
    _, res, _ = data[(tag, axis)]
    def loss(p):
        S, sig, d0 = p
        pr = predict(samples, S, abs(sig), d0, axis)
        v = sum(np.nansum((pr[u][win] - res[u][win]) ** 2) for u in VIEWS)
        return v if np.isfinite(v) else 1e9
    best = None
    for S0 in ([0., .25, -.25] if tag == "zero" else [-3.5, -2.5, 2.5, 3.5]):
        for s0 in (.3,):
            r = minimize(loss, [S0, s0, 0.], method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-7, maxiter=400))
            if best is None or r.fun < best.fun:
                best = r
    tot = sum(np.nansum(res[u][win] ** 2) for u in VIEWS)
    return best.x, best.fun, tot

out = {}
ONLY = sys.argv[1].split("|") if len(sys.argv) > 1 and sys.argv[1] != "all" else None
for name, kw in MODELS.items():
    if ONLY and not any(name.startswith(o) for o in ONLY):
        continue
    R = rays(n=8_000_000, **kw)
    samples = {}
    for axis in ("x", "y"):
        samples[axis] = {u: view_samples(R, u, 0) if axis == "x" else view_samples(R, 0, u) for u in VIEWS}
        # rotate y-view samples so that the y-axis plays the role of x in lsf(axis=1)
    lens0 = float(np.sum(samples["x"][0]["k"] * samples["x"][0]["lens"]) / samples["x"][0]["k"].sum())
    kap = [round(float(kappa(R, u, N_img=kw["N_img"])), 3) for u in (1, 2, 3, 4)]
    row = dict(kappa_u1_4=kap, lens_share_view0=round(lens0, 3))
    for tag in ("zero", "near"):
        for axis in ("x", "y"):
            p, f, tot = fit(samples[axis], tag, axis)
            row[f"{tag}_{axis}"] = dict(S=round(float(p[0]), 3), sigma_m=round(abs(float(p[1])), 3), d0=round(float(p[2]), 3),
                                        resid_frac=round(float(np.sqrt(f / tot)), 4))
    out[name] = row
    print(name, json.dumps(row), flush=True)
json.dump(out, open(str(OUT) + "/lsf_compare_%s_%s_%s.json" % ("all" if not ONLY else "_".join(ONLY), "-".join(ZG), "-".join(NG)), "w"), indent=1)
