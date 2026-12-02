"""P10's own white metrics (corner floor / pupil mean, edge-mid / centre, view(6,6)/centre) for each candidate model."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
import sys, json, numpy as np
from mla_wave import Cell, pixel_filter, sample
from fit_mc import XX, YY, CELL
from family import evaluate
meas = np.load(ROOT / "runs/20261021_13x13_white_mixing/white_microimage_MC.npy")
gb = -9.75 + .25 * (np.arange(78) + .5)
yy, xx = np.meshgrid(gb, gb, indexing="ij"); rr = np.hypot(xx, yy)
corner = (np.abs(np.abs(xx) - 6.5) <= .75) & (np.abs(np.abs(yy) - 6.5) <= .75)
def metrics(img):
    pupil = np.nanmean(img[rr <= 5.5]); c = np.nanmean(img[rr <= .5])
    edge = np.nanmean(img[(np.abs(np.abs(xx) - 6.5) <= .25) & (np.abs(yy) <= .5)])
    diag6 = np.nanmean(img[(np.abs(np.abs(xx) - 6) <= .5) & (np.abs(np.abs(yy) - 6) <= .5)])
    return dict(corner_over_pupil=round(float(np.nanmean(img[corner]) / pupil), 3), edge_over_centre=round(float(edge / c), 3),
                view66_over_centre=round(float(diag6 / c), 3))
print("measured MC", metrics(meas))
cell = Cell()
cases = {"T0 transparent g=f N2.8": (116.48, 2.8, 1.0, .3, 0.0),
         "chrome g=f N2.8 (no floor)": (116.48, 2.8, 0.0, .3, 0.0),
         "T1 transparent g140 N3.0 blur1.2": (140, 3.0, 1.0, 1.2, 0.0),
         "T2 transparent g128 N2.8 blur1.2 floor.16": (128, 2.8, 1.0, 1.2, .16),
         "O1 chrome g140 N3.0 blur0.8 floor.40": (140, 3.0, 0.0, .8, .40),
         "O2 chrome g152 N3.2 blur1.2 floor.11": (152, 3.2, 0.0, 1.2, .11)}
out = {}
for name, (g, N, tg, blur, fl) in cases.items():
    I, Mx, My = cell.run(g, 1 / (2 * N), t_gap=tg)
    W = pixel_filter(cell, I, blur)
    add = fl / (1 - fl) * W.mean()
    img = sample(cell, W, xx.ravel(), yy.ravel()).reshape(xx.shape) + add
    m = metrics(img)
    obs = meas[CELL]; ok = np.isfinite(obs); o = obs[ok] / np.nanmean(obs)
    p = img[CELL][ok]; p = p / p.mean()
    m["shape_rmse"] = round(float(np.sqrt(np.mean((p - o) ** 2))), 4)
    out[name] = m
    print(name, m, flush=True)
json.dump(out, open(str(OUT) + "/white_metrics.json", "w"), indent=1)
