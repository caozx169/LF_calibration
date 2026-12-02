"""Hot pixels as a sensor thermometer: excess of known hot pixels over same-phase, same-CFA neighbours (+-14 px)."""
import glob, os, re, json, numpy as np, cv2
from datetime import datetime
N = 4504
rd = lambda f: np.fromfile(f, np.uint8).reshape(N, N) if f.endswith('.raw') else cv2.imread(f, -1)
S = 'runs/mer3_7x7_20261116/source_raw/'
darks = sorted(glob.glob(S + '*/dark/*.raw'))
D = np.stack([rd(f) for f in darks]).astype(np.float32)
hot = np.argwhere(D.min(0) >= 15)
hot = hot[(hot[:, 0] > 20) & (hot[:, 0] < N - 20) & (hot[:, 1] > 20) & (hot[:, 1] < N - 20)]
print('stable hot pixels (>=15 DN in all 15 darks):', len(hot), 'median DN in F1.4 darks', np.median(D[:5, hot[:, 0], hot[:, 1]]))
off = [(dy, dx) for dy in (-14, 0, 14) for dx in (-14, 0, 14) if (dy, dx) != (0, 0)]
def excess(img):
    img = img.astype(np.float32)
    v = img[hot[:, 0], hot[:, 1]]
    nb = np.stack([img[hot[:, 0] + dy, hot[:, 1] + dx] for dy, dx in off])
    bg = np.median(nb, 0)
    ok = (v < 250) & (bg < 120) & (np.ptp(nb, 0) < 40)   # not clipped, not on a bright or busy patch
    return v - bg, ok
ref, _ = excess(D[:5].mean(0))
def score(f):
    e, ok = excess(rd(f))
    r = (e / ref)[ok]
    return (float(np.median(r)), int(ok.sum())) if ok.sum() >= 8 else (np.nan, int(ok.sum()))
t0 = datetime(2026, 11, 16, 16, 39, 44)
rows = []
for f in sorted(glob.glob(S + '*/*/*.raw'), key=os.path.basename):
    m = re.search(r'Pic_(\d{14})', f); t = datetime.strptime(m.group(1), '%Y%m%d%H%M%S')
    rows.append(((t - t0).total_seconds() / 60, os.path.basename(os.path.dirname(os.path.dirname(f))) + '/' + os.path.basename(os.path.dirname(f)), *score(f)))
print('--- 11/16, minutes since camera arrival 16:39:44: group, median hot-pixel excess relative to the F1.4 darks, pixels used')
import itertools
for key, grp in itertools.groupby(rows, key=lambda r: r[1]):
    g = list(grp); r = np.array([x[2] for x in g]); 
    print('  %5.1f-%5.1f min  %-14s  ratio median %.3f (min %.3f max %.3f)  n_frames %d  px used ~%d' % (g[0][0], g[-1][0], key, np.nanmedian(r), np.nanmin(r), np.nanmax(r), len(g), np.median([x[3] for x in g])))
print('--- 11/10 (20 ms exposure; camera powered ~18:39:09)')
w = sorted(glob.glob('runs/mer3_7x7_20261110/white_capture/frame_0*.tif'))
r = [score(f) for f in w]; print('  white 20:32 (+1.90 h): ratio', np.round([x[0] for x in r], 3), 'px used', [x[1] for x in r])
b = sorted(glob.glob('runs/mer3_7x7_20261110/checkerboards/source_raw/*.raw'))
r = np.array([score(f) for f in b]); print('  boards 23:31 (+4.87 h): ratio median %.3f (min %.3f max %.3f) px used ~%d, n=%d' % (np.nanmedian(r[:, 0]), np.nanmin(r[:, 0]), np.nanmax(r[:, 0]), np.median(r[:, 1]), len(b)))
json.dump({'rows_1116': rows}, open('runs/mer3_7x7_20261116/aperture_series/hot_pixels.json', 'w'))
