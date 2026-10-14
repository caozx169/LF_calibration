"""Compare field_calibration before and after robust fitting."""
import numpy as np
from scipy.io import loadmat

before = loadmat(r"D:\BBNC\Dataset\20260524\field_calib_assets\field_calibration_before_robust.mat")
after  = loadmat(r"D:\BBNC\Dataset\20260524\field_calib_assets\field_calibration.mat")

print("=== Global parameters ===")
for key in ['fielda', 'fieldb', 'fieldc']:
    b = before[key]
    a = after[key]
    print(f"\n{key}:")
    print(f"  Before:\n{b}")
    print(f"  After:\n{a}")
    print(f"  Delta:\n{a - b}")

print("\n=== Offset comparison ===")
off_b = before['fieldoffset']
off_a = after['fieldoffset']
print(f"Shape: {off_b.shape}")

# Compare per-block offset magnitude change
for bx in range(off_b.shape[0]):
    for by in range(off_b.shape[1]):
        ob = off_b[bx, by, :, :]
        oa = off_a[bx, by, :, :]
        delta = oa - ob
        mag_b = np.sqrt(np.sum(ob**2, axis=-1)).mean()
        mag_a = np.sqrt(np.sum(oa**2, axis=-1)).mean()
        mag_d = np.sqrt(np.sum(delta**2, axis=-1)).mean()
        print(f"  Block({bx},{by}): mean_offset before={mag_b:.4f} after={mag_a:.4f} "
              f"delta={mag_d:.4f}")

# Re-run the R2 analysis on NEW calibration data
print("\n=== R2 analysis on NEW calibration (box_half=100) ===")
impts2d = after['impts2d_valid']
depths = after['depths_valid'].reshape(-1)
uv_off = after['uv_offsets']
_, _, nv = impts2d.shape
ci = int(np.where((uv_off[:,0]==0) & (uv_off[:,1]==0))[0][0])
xc = impts2d[:,0,ci]; yc = impts2d[:,1,ci]

regions = [
    ("Center", 302.6, 195.6),
    ("Top-Left", 83.3, 65.7),
    ("Top-Right", 514.0, 60.2),
    ("Bottom-Left", 101.4, 336.1),
    ("Bottom-Right", 521.4, 336.7),
]

bh = 100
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
        if v == ci: continue
        dx = impts2d[pts, 0, v] - impts2d[pts, 0, ci]
        if np.ptp(dx) < 0.1: continue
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
