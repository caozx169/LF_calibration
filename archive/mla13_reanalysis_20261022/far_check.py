import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
tee("two_component_both_sides.txt")
import sys, numpy as np
from scipy.optimize import least_squares
from esf_lsf import stack
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
def g(x, a, m, s): return a * np.exp(-.5 * ((x - m) / s) ** 2)
def twocomp(x, y):
    best = None
    for c0 in np.linspace(-2.5, 2.5, 11):
        for c1 in np.linspace(-2.5, 2.5, 11):
            r = least_squares(lambda p: g(x, *p[:3]) + g(x, *p[3:]) - y, [.35, c0, .4, .12, c1, .8],
                              bounds=([0, -4, .15, 0, -4, .15], [3, 4, 1.5, 3, 4, 3]))
            if best is None or r.cost < best.cost: best = r
    a1, m1, s1, a2, m2, s2 = best.x
    if s1 > s2: a1, m1, s1, a2, m2, s2 = a2, m2, s2, a1, m1, s1     # core = narrower component
    return m1, s1, m2, s2, a2 * s2 / (a1 * s1 + a2 * s2)
fig, axs = plt.subplots(2, 3, figsize=(16, 7))
sets = [("nearzero_noarm", ["17", "18"], dict(), "zero 26.4 m"), ("nearzero_noarm", ["11"], dict(), "near 16.5 m"),
        ("farnoarm", ["43", "44", "45"], dict(bright=(-10, -7), dark=(7, 9)), "far 58.1 m (tile est.)"),
        ("farnoarm", ["38"], dict(bright=(-11, -8), dark=(8, 11)), "far 44.1 m")]
for tag, groups, win, label in sets:
    for axis in ("x", "y"):
        mid, res, z = stack(tag, groups, axis, **win)
        sel = (np.abs(mid) <= 6) & np.all([np.isfinite(res[k]) for k in range(-4, 5)], axis=0)
        m0 = np.nansum(mid[sel] * res[0][sel]) / np.nansum(res[0][sel])
        print(f"\n{label} axis {axis}: view: moment | narrow mu sig | broad mu sig share")
        for k in range(-4, 5):
            x = mid[sel] - m0; y = res[k][sel]
            mom = np.nansum(x * y) / np.nansum(y)
            m1, s1, m2, s2, f2 = twocomp(x, y)
            print("  %+d: %+.2f | %+.2f %.2f | %+.2f %.2f %.2f" % (k, mom, m1, s1, m2, s2, f2))
    if label.startswith("far 58"):
        for j, axis in enumerate(("x", "y")):
            mid, res, z = stack(tag, groups, axis, **win)
            for k in (-4, -2, 0, 2, 4):
                axs[j, 0 if k <= 0 else 1].plot(mid, res[k], label=f"{axis}={k}")
            for ax in axs[j, :2]: ax.set_xlim(-7, 7); ax.legend(fontsize=7); ax.axvline(0, color='k', lw=.4); ax.set_title(label + ' ' + axis)
    if label.startswith("far 44"):
        mid, res, z = stack(tag, groups, "x", **win)
        for k in (-4, -2, 0, 2, 4): axs[0, 2].plot(mid, res[k], label=f"x={k}")
        axs[0, 2].set_xlim(-7, 7); axs[0, 2].legend(fontsize=7); axs[0, 2].set_title(label)
fig.tight_layout(); fig.savefig(str(OUT) + "/lsf_far.png", dpi=70)
