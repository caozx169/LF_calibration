import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 9})
d = json.load(open(str(OUT) + "/family_white_microimage_MC.json"))
best = min(r["rmse"] for r in d)
fig, ax = plt.subplots(figsize=(7.2, 4.6))
for tg, col, lab in ((0.0, "#eb6834", "间隙镀铬（t=0）"), (0.5, "#8a8984", "间隙半透（t=0.5）"), (1.0, "#1baf7a", "间隙透光（t=1，无铬）")):
    rs = [r for r in d if r["t_gap"] == tg and r["rmse"] < .09]
    ax.scatter([r["rmse"] for r in rs], [r["kappa_axis"][0] for r in rs], s=[10 + 30 * r["floor_frac"] for r in rs],
               c=col, alpha=.55, edgecolors="none", label=lab)
ax.axvline(best * 1.15, color="#52514e", lw=.8, ls=":"); ax.text(best * 1.15 + .0005, 1.1, "最优RMSE的1.15倍", fontsize=8, color="#52514e")
ax.axhspan(.35, .44, color="#2a78d6", alpha=.12); ax.text(.0845, .395, "实测质心κ 0.35–0.44", ha="right", va="center", fontsize=8, color="#2a78d6")
ax.set(xlabel="视场中心白场微像二维形状RMSE（均值归一）", ylabel="同一模型预测的质心κ（u=±1）", xlim=(.046, .09), ylim=(.2, 1.2),
       title="白场拟合同样好的模型，预测的κ从0.28到1.06（点大小∝附加无角度底光）")
ax.legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig(str(OUT) + "/family_kappa.png", dpi=110); print("ok")
