"""Radial edge-spread functions of the bright disk in single views (u,0) and (0,v), u,v=-6..6.

Usage: esf_extract.py <groups,comma> <tag> [noarm]; noarm drops edge pixels within 12 deg of the
target cross arms (needed for small far targets).  Uses the archived target centre/radius of each frame (centre view), 10/20 white-derived lattice
and bilinear view sampling exactly as P11/P16.  Read-only on RAW and lattice files."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
import json, sys, collections
from pathlib import Path
import numpy as np, cv2
from analyze_20261019_circle_disparity import read_mono8, build_sampling_maps
RUN20 = (ROOT / "runs/20261020_recalibration")
frames = json.load(open(ROOT / "runs/20261021_circle_centroid_longrange/longrange_results.json", encoding="utf-8"))["frames"]
GROUPS = sys.argv[1].split(",")
NOARM = len(sys.argv) > 3 and sys.argv[3] == "noarm"
centers = np.load(RUN20 / "white/centers_ideal_yx.npy")
_, _, colunit, rowunit = build_sampling_maps(centers)
EDGES = np.arange(-14, 14.001, .2); MID = (EDGES[:-1] + EDGES[1:]) / 2
VIEWS = [(u, 0) for u in range(-6, 7)] + [(0, v) for v in range(-6, 7) if v]
SECT = {"R": 0., "B": 90., "L": 180., "T": 270.}
out = collections.defaultdict(list)
for f in frames:
    if f["group"] not in GROUPS:
        continue
    raw = read_mono8(RUN20 / "source_raw" / f["group"] / f["name"]).astype(np.float32)
    cx, cy = f["center_xy"]; R = f["radius"]
    reach = int(R + 20)
    x0, y0 = int(cx) - reach, int(cy) - reach
    cc = centers[y0:y0 + 2 * reach + 1, x0:x0 + 2 * reach + 1]
    yy, xx = np.mgrid[y0:y0 + 2 * reach + 1, x0:x0 + 2 * reach + 1].astype(float)
    rr = np.hypot(xx - cx, yy - cy) - R
    ang = (np.degrees(np.arctan2(yy - cy, xx - cx)) + 360) % 360
    idx = np.digitize(rr, EDGES) - 1
    prof = np.full((len(VIEWS), 4, len(MID)), np.nan)
    for i, (u, v) in enumerate(VIEWS):
        mx = (cc[..., 1] + u * colunit[0] + v * rowunit[0]).astype(np.float32)
        my = (cc[..., 0] + u * colunit[1] + v * rowunit[1]).astype(np.float32)
        img = cv2.remap(raw, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        for j, a0 in enumerate(SECT.values()):
            da = np.abs((ang - a0 + 180) % 360 - 180)
            arm = np.abs(((ang + 45) % 90) - 45) < 12
            sel = (da <= 35) & (idx >= 0) & (idx < len(MID))
            if NOARM:
                sel &= ~arm
            s = np.bincount(idx[sel], weights=img[sel], minlength=len(MID)); n = np.bincount(idx[sel], minlength=len(MID))
            with np.errstate(invalid="ignore"):
                prof[i, j] = s / n
    out[f["group"]].append(dict(name=f["name"], ref=f["reference_m"], R=R, cxy=[cx, cy], prof=prof.tolist()))
    print(f["group"], f["name"][-30:], flush=True)
json.dump(dict(views=VIEWS, sectors=list(SECT), mid=MID.tolist(), groups=out), open(OUT / f"esf_{sys.argv[2]}.json", "w"))
