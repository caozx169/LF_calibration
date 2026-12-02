"""For every model on a (gap transmission, g, cone) grid: white-fit RMSE on a measured micro-image
and the centroid baseline fraction kappa_u it implies for views along the axis and diagonal."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
import json, sys, time, itertools
import numpy as np
from mla_wave import Cell, pixel_filter, sample, PIX
from fit_mc import XX, YY, CELL

TH_NOM = 1 / 5.6
U = np.arange(1, 7)


def evaluate(cell, I, Mx, meas, blurs=(0, .4, .8, 1.2, 1.6, 2.0)):
    obs = meas[CELL]; ok = np.isfinite(obs); obs = obs[ok] / np.nanmean(obs)
    rows = []
    for b in blurs:
        W = pixel_filter(cell, I, b)
        pred = sample(cell, W, XX[CELL][ok], YY[CELL][ok])
        mc = W.mean()
        Wt = pixel_filter(cell, I, b, tri=True); Mt = pixel_filter(cell, Mx, b, tri=True)
        for allow in (False, True):
            if allow:
                coef, *_ = np.linalg.lstsq(np.c_[pred, np.full_like(pred, mc)], obs, rcond=None)
                if coef[1] < 0:
                    continue
            else:
                coef = np.array([pred @ obs / (pred @ pred), 0.])
            fit = coef[0] * pred + coef[1] * mc
            rmse = float(np.sqrt(np.mean((fit - obs) ** 2)))
            add = coef[1] * mc / coef[0]                     # uniform floor in I units, carries theta=0
            ax = sample(cell, Mt, U, 0 * U) / (sample(cell, Wt, U, 0 * U) + add) / (TH_NOM * U / 6.5)
            dg = sample(cell, Mt, U, U) / (sample(cell, Wt, U, U) + add) / (TH_NOM * U / 6.5)
            rows.append(dict(blur=b, floor=allow, floor_frac=float(add / (W.mean() + add)), rmse=rmse,
                             kappa_axis=ax.tolist(), kappa_diag=dg.tolist()))
    return rows


if __name__ == "__main__":
    name = sys.argv[1]
    meas = np.load(ROOT / f"runs/20261021_13x13_white_mixing/{name}.npy")
    cell = Cell()
    out = []
    t0 = time.time()
    for tg in (0.0, 0.5, 1.0):
        for g, N in itertools.product([95, 105, 116.48, 128, 140, 152, 165, 180], [6.4, 6.0, 5.6, 5.2, 4.8, 4.4, 4.0]):
            th = 1 / N
            I, Mx, My = cell.run(g, th, t_gap=tg)
            for r in evaluate(cell, I, Mx, meas):
                r.update(t_gap=tg, g=g, N_img=N / 2, r_img_px=g * th / PIX)
                out.append(r)
        print("t_gap", tg, round(time.time() - t0), "s", flush=True)
        json.dump(out, open(str(OUT) + f"/family_{name}.json", "w"))
