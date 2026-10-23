"""Model-light check: fit each view's LSF as core + secondary Gaussian and track both centres."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
tee("two_component_near_zero.txt")
import sys, numpy as np
from scipy.optimize import least_squares
from esf_lsf import stack
def g(x, a, m, s): return a * np.exp(-.5 * ((x - m) / s) ** 2)
for tag, groups in [("near", ["11"]), ("near", ["10"]), ("near", ["09"]), ("near", ["08"]), ("zero", ["17", "18"])]:
    for axis in ("x", "y"):
        mid, res, z = stack(tag, groups, axis)
        sel = np.abs(mid) <= 6
        m0 = np.nansum(mid * res[0]) / np.nansum(res[0])
        rows = []
        for k in range(-5, 6):
            y = res[k][sel]; x = mid[sel] - m0
            mom = float(np.nansum(x * y) / np.nansum(y))
            best = None
            for c0 in np.linspace(-2.5, 2.5, 11):
                for c1 in np.linspace(-2.5, 2.5, 11):
                    p0 = [.35, c0, .5, .12, c1, .9]
                    try:
                        r = least_squares(lambda p: g(x, *p[:3]) + g(x, *p[3:]) - y, p0,
                                          bounds=([0, -4, .2, 0, -4, .2], [2, 4, 1.5, 2, 4, 3]))
                    except Exception:
                        continue
                    if best is None or r.cost < best.cost:
                        best = r
            a1, m1, s1, a2, m2, s2 = best.x
            if a1 * s1 < a2 * s2:  # label the larger-flux component as the core
                a1, m1, s1, a2, m2, s2 = a2, m2, s2, a1, m1, s1
            f2 = a2 * s2 / (a1 * s1 + a2 * s2)
            rows.append((k, mom, m1, s1, m2, s2, f2, np.sqrt(2 * best.cost / sel.sum())))
        print(f"\n{tag} {groups} Z={z:.1f} m  axis {axis}   view: moment | core mu,sig | second mu,sig, flux share | rms")
        for r in rows:
            print("  %+d: %+.2f | %+.2f %.2f | %+.2f %.2f %.2f | %.3f" % r)
