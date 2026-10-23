"""Measured vs geometric-model view LSFs (fitted S, sigma, d0 from the logs) for T1, O1, P10."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
import sys, json, re, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from ray_lsf import rays, view_samples, lsf
from esf_lsf import stack
plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 9})
rows = {}
for f in ("lsf_compare.log", "lsf_compare2.log"):
    for line in open(f"{OUT}/{f}", encoding="utf-8"):
        if "kappa_u1_4" in line:
            name, js = line.split(" {", 1); rows[name.split()[0]] = json.loads("{" + js)
MODELS = {"T1": ("透光间隙，g=140 μm，N=3.0，无底光", dict(g=140, N_img=3.0, t_gap=1, blur_px=1.2)),
          "O1": ("镀铬，g=140 μm，N=3.0，40%无角度底光", dict(g=140, N_img=3.0, t_gap=0, blur_px=.8, floor_frac=.40)),
          "P10": ("P10读法：镀铬，g=f，约60%无角度底光", dict(g=116.48, N_img=2.8, t_gap=0, blur_px=.3, floor_frac=.67))}
data = {t: stack(t, g, "x") for t, g in (("zero", ["17", "18"]), ("near", ["11"]))}
mid = data["zero"][0]; edges = np.r_[mid - .1, mid[-1] + .1]
views = (-3, 0, 3)
fig, axs = plt.subplots(2, 3, figsize=(13, 6.6), sharex=True)
cols = {"T1": "#1baf7a", "O1": "#eb6834", "P10": "#2a78d6"}
for key, (label, kw) in MODELS.items():
    R = rays(n=8_000_000, **kw)
    for i, tag in enumerate(("zero", "near")):
        p = rows[key][f"{tag}_x"]
        for j, u in enumerate(views):
            V = view_samples(R, u, 0)
            h = lsf(V, p["S"], edges, p["sigma_m"])
            h = np.interp(mid, mid + p["d0"], h)
            axs[i, j].plot(mid, h, color=cols[key], lw=1.4, label=f"{key}: {label}（残差{p['resid_frac']:.2f}）" if j == 0 else None)
for i, tag in enumerate(("zero", "near")):
    _, res, z = data[tag]
    for j, u in enumerate(views):
        ax = axs[i, j]; ax.plot(mid, res[u], color="#0b0b0b", lw=2.2, label="实测" if j == 0 else None, zorder=0)
        ax.set_xlim(-5, 5); ax.axvline(0, color="#8a8984", lw=.5)
        ax.set_title(f"{'26.4 m（近零视差）' if tag == 'zero' else '16.5 m（离焦）'}  视角 u={u:+d}")
        ax.set_xlabel("沿x的边缘位移（子视图像素）")
    axs[i, 0].legend(fontsize=7, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(str(OUT) + "/lsf_models.png", dpi=110)
print("saved")
