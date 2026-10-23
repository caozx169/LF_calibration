"""Fix the white-derived pupil-image radius (r_img ~7.2 px) and scan the MLA-sensor gap g: white RMSE and kappa."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
tee("gap_scan.txt")
import sys, numpy as np
from mla_wave import Cell, PIX
from family import evaluate
meas = np.load(ROOT / "runs/20261021_13x13_white_mixing/white_microimage_MC.npy")
cell = Cell()
print("g/um  N_img  t_gap  blur  white_rmse  kappa_axis(u=1..4)   [lensed-only kappa = 116.48/g = ...]")
for g in (116.48, 123, 130, 140):
    th = 7.2 * PIX / g
    for tg in (1.0, 0.0):
        I, Mx, My = cell.run(g, th, t_gap=tg)
        for r in evaluate(cell, I, Mx, meas, blurs=(.8, 1.2)):
            if r["floor"]:
                continue
            print("%6.1f  %.2f  %.0f  %.1f  %.4f  %s  [%.3f]" % (g, 1 / (2 * th), tg, r["blur"], r["rmse"], np.round(r["kappa_axis"][:4], 3).tolist(), 116.48 / g))
