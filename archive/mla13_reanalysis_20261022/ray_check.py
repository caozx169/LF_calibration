import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
tee("ray_check.txt")
import sys, numpy as np
from ray_lsf import rays, kappa, view_samples
for tag, kw, N in [("design focus, transparent", dict(g=116.48, N_img=2.8, t_gap=1), 2.8),
                   ("design focus, chrome", dict(g=116.48, N_img=2.8, t_gap=0), 2.8),
                   ("T: transparent g140 N3.0 blur1.2", dict(g=140, N_img=3.0, t_gap=1, blur_px=1.2), 3.0),
                   ("O+F: chrome g140 N3.0 blur0.8 floor0.40", dict(g=140, N_img=3.0, t_gap=0, blur_px=.8, floor_frac=.40), 3.0),
                   ("P10: chrome g=f N2.8 floor0.616", dict(g=116.48, N_img=2.8, t_gap=0, blur_px=.3, floor_frac=.616), 2.8)]:
    R = rays(**kw)
    print(tag, "kappa u1..6:", [round(float(kappa(R, u, N_img=N)), 3) for u in range(1, 7)])
    for u in (0, 3):
        V = view_samples(R, u, 0)
        print("   view", u, "spatial offset mean %.3f lenslet; lens share %.3f" % (np.sum(V["k"] * V["dx"][:, 0]) / V["k"].sum(), np.sum(V["k"] * V["lens"]) / V["k"].sum()))
