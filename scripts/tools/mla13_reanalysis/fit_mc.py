"""Grid-fit the field-centre white micro-image (P10 MC zone) with explicit MLA models."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
import json, sys, time, itertools
import numpy as np
from mla_wave import Cell, pixel_filter, sample, PIX

HALF, BIN = 9.75, .25
gb = -HALF + BIN * (np.arange(78) + .5)
YY, XX = np.meshgrid(gb, gb, indexing="ij")
CELL = (np.abs(XX) <= 6.5) & (np.abs(YY) <= 6.5)


def load(name):
    m = np.load(ROOT / f"runs/20261021_13x13_white_mixing/{name}.npy")
    return m


def model_maps(cell, I, Mx, blur):
    W = pixel_filter(cell, I, blur)
    return W


def inner_fit(cell, I, meas, allow_floor, blurs=(0, .3, .5, .7, .9, 1.2)):
    obs = meas[CELL]; ok = np.isfinite(obs); obs = obs[ok] / np.nanmean(obs)
    best = None
    for b in blurs:
        W = pixel_filter(cell, I, b)
        pred = sample(cell, W, XX[CELL][ok], YY[CELL][ok])
        mean_cell = W.mean()
        if allow_floor:
            A = np.c_[pred, np.full_like(pred, mean_cell)]
            coef, *_ = np.linalg.lstsq(A, obs, rcond=None)
            if coef[1] < 0:
                coef = np.array([pred @ obs / (pred @ pred), 0.])
        else:
            coef = np.array([pred @ obs / (pred @ pred), 0.])
        fit = coef[0] * pred + coef[1] * mean_cell
        rmse = float(np.sqrt(np.mean((fit - obs) ** 2)))
        floor_frac = float(coef[1] * mean_cell / (coef[0] * mean_cell + coef[1] * mean_cell))
        if best is None or rmse < best["rmse"]:
            best = dict(rmse=rmse, blur=b, a=float(coef[0]), floor_frac=floor_frac)
    return best


if __name__ == "__main__":
    meas = load(sys.argv[1] if len(sys.argv) > 1 else "white_microimage_MC")
    cell = Cell()
    gs = [100, 108, 116.48, 125, 134, 144, 155]
    ths = [1 / 6.4, 1 / 6.0, 1 / 5.6, 1 / 5.2, 1 / 4.8, 1 / 4.4]
    out = []
    t0 = time.time()
    for tg in (0.0, 1.0):
        for g, th in itertools.product(gs, ths):
            I, Mx, My = cell.run(g, th, t_gap=tg)
            for fl in (False, True):
                r = inner_fit(cell, I, meas, fl)
                r.update(t_gap=tg, g=g, theta=th, N=1 / (2 * th), floor=fl, r_img_px=g * th / PIX)
                out.append(r)
        print("t_gap", tg, "done", round(time.time() - t0), "s", flush=True)
    json.dump(out, open(str(OUT) + "/fit_grid_%s.json" % (sys.argv[1] if len(sys.argv) > 1 else "MC"), "w"), indent=1)
    for tg in (0.0, 1.0):
        for fl in (False, True):
            rows = sorted([r for r in out if r["t_gap"] == tg and r["floor"] == fl], key=lambda r: r["rmse"])[:4]
            for r in rows:
                print("t_gap %.0f floor %d  g %.1f N %.2f r_img %.2f px blur %.1f floor_frac %.3f rmse %.4f" % (
                    tg, fl, r["g"], r["N"], r["r_img_px"], r["blur"], r["floor_frac"], r["rmse"]))
