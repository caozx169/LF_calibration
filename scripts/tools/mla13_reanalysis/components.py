"""Lens-only vs gap-only light at the sensor: flux share and first angular moment per view."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
tee("components.txt")
import sys, numpy as np
import mla_wave
from mla_wave import Cell, pixel_filter, sample, PIX

class Split(Cell):
    lens_amp = 1.0
    def transmission(self, lam, f_um, t_gap, conic=0.0, a4=0.0):
        T = super().transmission(lam, f_um, 0.0, conic, a4) * self.lens_amp
        return T + (1 - self.cover) * t_gap

TH_NOM = 1 / 5.6
U = np.arange(0, 7)
def report(tag, g, N_img, blur=0.0):
    th = 1 / (2 * N_img)
    res = {}
    for name, la, tg in [("lens", 1, 0), ("gap", 0, 1), ("both", 1, 1)]:
        c = Split(); c.lens_amp = la
        I, Mx, _ = c.run(g, th, t_gap=tg)
        Wt = pixel_filter(c, I, blur, tri=True); Mt = pixel_filter(c, Mx, blur, tri=True)
        res[name] = (Wt, Mt, c)
    c = res["both"][2]
    Wl, Ml, _ = res["lens"]; Wg, Mg, _ = res["gap"]; Wb, Mb, _ = res["both"]
    norm = Wb.mean()
    print(f"\n== {tag}: g={g} um, N_img={N_img}, r_img={g*th/PIX:.2f} px, blur={blur}")
    print("cell-mean flux share: lens %.3f gap %.3f (sum %.3f, both %.3f)" % (Wl.mean()/norm, Wg.mean()/norm, (Wl.mean()+Wg.mean())/norm, 1))
    for lab, sx, sy in [("axis", U, 0*U), ("diag", U, U)]:
        wl = sample(c, Wl, sx, sy); wg = sample(c, Wg, sx, sy); wb = sample(c, Wb, sx, sy)
        tl = sample(c, Ml, sx, sy) / wl; tg_ = sample(c, Mg, sx, sy) / wg; tb = sample(c, Mb, sx, sy) / wb
        print(lab, "u        ", U.tolist())
        print(lab, "W/W(0)    ", np.round(wb / wb[0], 3).tolist())
        print(lab, "gap share ", np.round(wg / (wl + wg), 3).tolist())
        with np.errstate(divide="ignore", invalid="ignore"):
            print(lab, "kappa lens", np.round(tl / (TH_NOM * np.maximum(U, 1e-9) / 6.5), 3).tolist())
            print(lab, "rho gap   ", np.round(tg_ / th, 3).tolist(), "(gap mean pupil coord, + = same side as lensed)")
            print(lab, "kappa all ", np.round(tb / (TH_NOM * np.maximum(U, 1e-9) / 6.5), 3).tolist())
    print("corner W/W(0): %.3f  edge-mid W/W(0): %.3f" % (sample(c, Wb, 6.5, 6.5) / sample(c, Wb, 0, 0), sample(c, Wb, 6.5, 0) / sample(c, Wb, 0, 0)))

report("design focus, nominal cone", 116.48, 2.8)
report("design focus, nominal cone, 0.8 px blur", 116.48, 2.8, 0.8)
