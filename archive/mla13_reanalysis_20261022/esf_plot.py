import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
tee("lsf_first_moments.txt")
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from esf_lsf import stack
sets = [("near", ["11"], "x"), ("near", ["11"], "y"), ("zero", ["17", "18"], "x"), ("far", ["43", "44", "45"], "x"), ("far", ["43", "44", "45"], "y")]
fig, axs = plt.subplots(len(sets), 2, figsize=(14, 3.2 * len(sets)))
for row, (tag, groups, axis) in zip(axs, sets):
    mid, res, z = stack(tag, groups, axis)
    for k in (-4, -3, -2, -1, 0):
        row[0].plot(mid, res[k], label=f"{axis}={k}")
    for k in (0, 1, 2, 3, 4):
        row[1].plot(mid, res[k], label=f"{axis}={k}")
    for ax in row:
        ax.set_xlim(-8, 8); ax.axvline(0, color="k", lw=.4); ax.axhline(0, color="k", lw=.4); ax.legend(fontsize=7)
        ax.set_title(f"{tag} {groups} {z:.1f} m  LSF along {axis}")
fig.tight_layout(); fig.savefig(str(OUT) + "/lsf.png", dpi=70)
for tag, groups, axis in sets:
    mid, res, z = stack(tag, groups, axis)
    m0 = np.nansum(mid * res[0]) / np.nansum(res[0])
    print(tag, groups, axis, "Z %.1f" % z, "first-moment shift vs view0 per |k|:",
          {k: round(float(np.nansum(mid * res[k]) / np.nansum(res[k]) - m0), 3) for k in range(-6, 7) if k})
