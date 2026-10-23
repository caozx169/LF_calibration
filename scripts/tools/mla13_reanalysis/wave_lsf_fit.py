"""Near-group (16.5 m) LSF fit with wave-model angular kernels: LSF_u = hist_S(rho; K(u,rho)) * Gauss(sigma_sp)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
import sys, json, numpy as np
from scipy.optimize import minimize
from wave_kernels import kernels
from esf_lsf import stack
rng = np.random.default_rng(3)
VIEWS = list(range(-4, 5))
MODELS = {
    "T0 transparent g=f N2.8": (116.48, 2.8, 1.0, .3, 0.0),
    "T1 transparent g140 N3.0 blur1.2": (140, 3.0, 1.0, 1.2, 0.0),
    "T2 transparent g128 N2.8 blur1.2 floor.16": (128, 2.8, 1.0, 1.2, .16),
    "O1 chrome g140 N3.0 blur0.8 floor.40": (140, 3.0, 0.0, .8, .40),
    "O2 chrome g152 N3.2 blur1.2 floor.11": (152, 3.2, 0.0, 1.2, .11),
    "P10 chrome g=f N2.8 blur0.3 floor share .62": (116.48, 2.8, 0.0, .3, .67),
}
group = sys.argv[1] if len(sys.argv) > 1 else "11"
tee(f"wave_lsf_fit_{group}.log")
meas = {ax: stack("near", [group], ax) for ax in ("x", "y")}
mid = meas["x"][0]; edges = np.r_[mid - .1, mid[-1] + .1]; win = np.abs(mid) <= 6
PHI = np.radians(np.linspace(-35, 35, 141))
out = {}
for name, (g, N, tg, blur, floor) in MODELS.items():
    pos = [(u, 0) for u in VIEWS] + [(0, u) for u in VIEWS]
    rho, K = kernels(g, N, tg, pos, blur)
    # angle-free floor: uniform over the pupil, flux share relative to the cell-mean irradiance
    Kmean = K.mean(axis=0).mean()
    if floor:
        K = K + floor / (1 - floor) * Kmean
    share0 = 1 - (floor / (1 - floor) * Kmean) / K[:, VIEWS.index(0)].mean() if floor else 0.0
    kap = []
    for u in (1, 2, 3, 4):
        ku = K[:, VIEWS.index(u)]
        kap.append(float(-(np.sum(ku * rho[:, 0]) / ku.sum()) * (1 / (2 * N)) / ((1 / 5.6) * u / 6.5)))
    row = dict(kappa_u1_4=[round(k, 3) for k in kap], floor_share_view0=round(float(1 - share0) if floor else 0.0, 3))
    for ax_i, ax in enumerate(("x", "y")):
        _, res, z = meas[ax]
        cols = [VIEWS.index(u) + (0 if ax == "x" else len(VIEWS)) for u in VIEWS]
        # projected pupil coordinate along the edge normal, with the phi spread of the +/-35 deg sectors
        a = rho[:, ax_i][:, None] * np.cos(PHI)[None] + rho[:, 1 - ax_i][:, None] * np.sin(PHI)[None]
        def pred(S, sig, d0):
            o = {}
            t = np.arange(-30, 31) * .2
            kern = np.exp(-.5 * (t / max(abs(sig), .05)) ** 2); kern /= kern.sum()
            for u, c in zip(VIEWS, cols):
                h, _ = np.histogram(S * a.ravel() + d0, bins=edges, weights=np.repeat(K[:, c], len(PHI)))
                h = h / h.sum() / .2
                o[u] = np.convolve(h, kern, mode="same")
            return o
        def loss(p):
            o = pred(*p)
            v = sum(np.nansum((o[u][win] - res[u][win]) ** 2) for u in VIEWS)
            return v if np.isfinite(v) else 1e9
        best = None
        for S0 in (-3.5, -2.5, 2.5, 3.5):
            r = minimize(loss, [S0, .5, 0.], method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-8, maxiter=250))
            if best is None or r.fun < best.fun:
                best = r
        tot = sum(np.nansum(res[u][win] ** 2) for u in VIEWS)
        o = pred(*best.x)
        per_view = {u: round(float(np.sqrt(np.nansum((o[u][win] - res[u][win]) ** 2) / np.nansum(res[u][win] ** 2))), 3) for u in VIEWS}
        row[ax] = dict(S=round(float(best.x[0]), 3), sigma_sp=round(abs(float(best.x[1])), 3), d0=round(float(best.x[2]), 3),
                       resid_frac=round(float(np.sqrt(best.fun / tot)), 4), per_view=per_view)
        np.save(str(OUT) + f"/wavepred_{group}_{ax}_{name.split()[0]}.npy", np.array([o[u] for u in VIEWS]))
    out[name] = row
    print(name, json.dumps(row), flush=True)
json.dump(out, open(str(OUT) + f"/wave_lsf_fit_{group}.json", "w"), indent=1)
