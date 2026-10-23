import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
import json, numpy as np
def load(tag):
    return json.load(open(f"{OUT}/esf_{tag}.json"))
def lsf_x(prof_view, mid, axis="x", bright=(-13, -9), dark=(9, 13)):
    """x-oriented LSF from right/left sectors (or y from bottom/top). prof_view: [4 sectors, nbins]"""
    S = {"R": 0, "B": 1, "L": 2, "T": 3}
    a, b = ("R", "L") if axis == "x" else ("B", "T")
    out = []
    for s, sign in ((a, 1), (b, -1)):
        e = np.array(prof_view[S[s]], float)
        br = np.nanmean(e[(mid >= bright[0]) & (mid <= bright[1])]); dk = np.nanmean(e[(mid >= dark[0]) & (mid <= dark[1])])
        en = (e - dk) / (br - dk)
        l = -np.gradient(en, mid)          # bump at the edge, vs outward radius
        if sign < 0:
            l = l[::-1]                    # outward of the left/top edge is -x/-y
        out.append(l)
    return np.mean(out, axis=0), out
def stack(tag, groups, axis="x", **win):
    d = load(tag); mid = np.array(d["mid"]); views = [tuple(v) for v in d["views"]]
    res = {}
    for k in (range(-6, 7)):
        vi = views.index((k, 0) if axis == "x" else (0, k))
        L = [lsf_x(fr["prof"][vi], mid, axis, **win)[0] for g in groups for fr in d["groups"][g]]
        res[k] = np.nanmean(L, axis=0)
    refs = [fr["ref"] for g in groups for fr in d["groups"][g]]
    return mid, res, float(np.mean(refs))
