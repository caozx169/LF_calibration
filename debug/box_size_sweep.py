"""Corner-based R² vs box_half size sweep."""
import numpy as np
from scipy.io import loadmat

mat = loadmat(r"D:\BBNC\Dataset\20260524\field_calib_assets\field_calibration.mat")
impts2d = mat["impts2d_valid"]
depths = mat["depths_valid"].reshape(-1)
uv_off = mat["uv_offsets"]
_, _, nv = impts2d.shape
ci = int(np.where((uv_off[:,0]==0)&(uv_off[:,1]==0))[0][0])
xc = impts2d[:,0,ci]; yc = impts2d[:,1,ci]

regions = [
    ("Center", 302.6, 195.6),
    ("Top-Left", 83.3, 65.7),
    ("Top-Right", 514.0, 60.2),
    ("Bottom-Left", 101.4, 336.1),
    ("Bottom-Right", 521.4, 336.7),
]

for bh in [100, 60, 40, 25, 15]:
    print(f"\n=== box_half = {bh} ===")
    header = f"{'Region':>14} {'N':>5} {'med_R2':>9} {'mean_R2':>9} {'RMS_res':>9} {'rel%':>7}"
    print(header)
    print("-" * len(header))
    for rname, rx, ry in regions:
        mask = ((xc >= rx-bh) & (xc <= rx+bh) &
                (yc >= ry-bh) & (yc <= ry+bh) &
                np.all(np.isfinite(impts2d), axis=(1,2)))
        pts = np.where(mask)[0]
        if len(pts) < 5:
            print(f"{rname:>14} {len(pts):5d}   (too few)")
            continue
        z = depths[pts]; inv_z = 1.0 / z
        r2s = []; rmss = []; rels = []
        for v in range(nv):
            if v == ci:
                continue
            dx = impts2d[pts, 0, v] - impts2d[pts, 0, ci]
            if np.ptp(dx) < 0.1:
                continue
            c = np.polyfit(inv_z, dx, 1)
            res = dx - np.polyval(c, inv_z)
            ss_r = np.sum(res**2)
            ss_t = np.sum((dx - np.mean(dx))**2)
            r2 = 1 - ss_r/ss_t if ss_t > 1e-12 else 0
            rms = np.sqrt(np.mean(res**2))
            r2s.append(r2)
            rmss.append(rms)
            rels.append(rms / np.ptp(dx) * 100)
        if r2s:
            print(f"{rname:>14} {len(pts):5d} {np.median(r2s):9.5f} "
                  f"{np.mean(r2s):9.5f} {np.mean(rmss):9.4f} {np.mean(rels):7.2f}")
