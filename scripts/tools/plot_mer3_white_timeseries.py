"""Render measured MER3 time-series observations; does not recalculate metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(run, output, through_minutes=None):
    data = json.loads((run / "analysis/observations.json").read_text(encoding="utf-8"))
    rows = [r for r in data["rows"] if through_minutes is None or r["elapsed_minutes"] <= through_minutes + .01]
    if not rows:
        raise ValueError("No observations in the selected interval")
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False,
                         "font.size": 11, "axes.titlesize": 13})
    t = np.array([r["elapsed_minutes"] for r in rows])
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.8), constrained_layout=True)
    blue, orange = "#2367a8", "#d87528"
    ax = axes[0, 0]
    ax.plot(t, [r["sensor_temperature_c"] for r in rows], ".-", color="#b94440", markersize=4)
    ax.set(title="SDK传感器温度", ylabel="温度（°C）")
    ax = axes[0, 1]
    for axis, color, label in (("u", blue, "横向 u"), ("v", orange, "纵向 v")):
        ax.plot(t, [r["refitted_grid"][f"fwhm_{axis}_px"] for r in rows], ".-",
                color=color, label=label, markersize=4)
    ax.set(title="白场中心剖面的半高全宽", ylabel="宽度（px）")
    ax.legend(frameon=False)
    ax = axes[1, 0]
    for index, color, label in ((1, blue, "横向 x"), (0, orange, "纵向 y")):
        ax.plot(t, [r["grid_center_shift_yx_px"][index] for r in rows], ".-",
                color=color, label=label, markersize=4)
    ax.set(title="图像格点中心相对首组的变化", ylabel="坐标变化（px）")
    ax.legend(frameon=False)
    ax = axes[1, 1]
    ax.plot(t, [r["mean_dn"] for r in rows], ".-", color="#48805b", markersize=4)
    ax.set(title="原生白场的全图均值", ylabel="亮度（DN）")
    for ax in axes.flat:
        ax.set_xlabel("连续采集开始后（分钟）")
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, max(1, float(t.max())))
    fig.suptitle("固定光圈白场：剖面、格点与温度的时序读数", fontsize=16)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)
    print(json.dumps({"output": str(output), "samples": len(rows), "through_minutes": float(t.max())}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--through-minutes", type=float)
    args = p.parse_args()
    plot(args.run, args.output, args.through_minutes)
