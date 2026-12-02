"""Per-cell refit of full-aperture blur growth (tilted boards): per-edge rise from
cv2.estimateChessboardSharpness vs per-corner PnP inverse depth. Run after
measure_mer3_fnumber_blur_growth with the same --out and --sets (reads its corners
and fnumber.json).

Each edge also carries the fraction of lenslets around it that hold at least one
native pixel at the 8-bit ceiling (>= CLIP_DN), so the fit can be repeated on
unclipped cells only.
"""
import argparse
import sys
import numpy as np, cv2, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for _p in (str(_HERE), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from measure_mer3_fnumber_blur_growth import SETS, grid_of, read_raw, view, to8, OFFS, vfit
from analyze_mer3_angular_mixing import central_pnp

CLIP_DN = 254  # this camera piles up at 254 and 255
CLIP_CLASSES = {'all': (0, 1.01), 'clip<2%': (0, .02), 'clip<10%': (0, .10), 'clip>30%': (.30, 1.01), 'clip>60%': (.60, 1.01)}


def cells(args):
    f, key, cr = args
    cv2.setNumThreads(1)
    raw, g = read_raw(f), grid_of(key)
    img = sum(view(raw, g, *OFFS[k], 'G') for k in range(49)) / 49
    _, s = cv2.estimateChessboardSharpness(to8(img), (11, 8), cr.reshape(-1, 1, 2).astype(np.float32))
    dy, dx = np.mgrid[-3:4, -3:4]
    clipped = ((raw[g[..., 0, None, None] + dy, g[..., 1, None, None] + dx] >= CLIP_DN).any((-1, -2))).astype(np.float32)
    h = max(2, int(round(.5 * np.median(np.linalg.norm(np.diff(cr, axis=1), axis=-1)))))  # half a square
    local = cv2.blur(clipped, (2 * h + 1, 2 * h + 1))
    px = np.clip(np.rint(s[:, 0]).astype(int), 0, local.shape[1] - 1)
    py = np.clip(np.rint(s[:, 1]).astype(int), 0, local.shape[0] - 1)
    hull = np.zeros(local.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(cr.reshape(-1, 2).astype(np.float32)).astype(np.int32), 1)
    return s[:, :3], local[py, px], float(clipped[hull > 0].mean())


def robust(x, y, sel):
    """vfit, then drop >4 MAD residuals and refit. None when the selection cannot constrain k."""
    if sel.sum() < 30 or np.ptp(x[sel]) < .4:
        return None, None
    fit = vfit(x[sel], y[sel])
    r = y - np.hypot(fit['b0_px'], fit['k_px_m'] * (x - fit['x0_inv_m']))
    mad = np.median(np.abs(r[sel] - np.median(r[sel])))
    g2 = sel & (np.abs(r) < 4 * 1.4826 * mad)
    fit2 = vfit(x[g2], y[g2])
    fit2.update(n=int(g2.sum()), x_range=[float(x[g2].min()), float(x[g2].max())])
    return fit, fit2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/mer3_7x7_20261110/fnumber_blur_growth')
    ap.add_argument('--sets', default='n10,o12')
    a = ap.parse_args()
    OUT, keys = Path(a.out), a.sets.split(',')
    fn = json.load(open(OUT / 'fnumber.json', encoding='utf-8'))
    res = {}
    for key in keys:
        c = np.load(OUT / f'corners49_{key}.npy')
        K, D, rms, Z = central_pnp(c)
        z0 = fn['sets'][key]['z0_used_m']
        files = sorted(Path('.').glob(SETS[key]['boards']))
        ok = [i for i in range(len(files)) if np.isfinite(c[i, 24]).all()]
        with ProcessPoolExecutor(20) as ex:
            S = list(ex.map(cells, [(str(files[i]), key, c[i, 24]) for i in ok]))
        xs, ys, cf, fi = [], [], [], []
        for i, (s, clip, _) in zip(ok, S):
            cr = c[i, 24].reshape(-1, 2)
            # inverse depth at cell edge position: inverse-distance weighting of 4 nearest corners
            dd = np.linalg.norm(cr[None] - s[:, None, :2], axis=2)
            nn = np.argsort(dd, 1)[:, :4]
            w = 1 / (np.take_along_axis(dd, nn, 1) + 1e-3)
            iz = (w * (1 / Z[i])[nn]).sum(1) / w.sum(1)
            xs.append(iz - 1 / z0); ys.append(s[:, 2]); cf.append(clip); fi.append(np.full(len(clip), i))
        x, y, cf, fi = map(np.concatenate, (xs, ys, cf, fi))
        good = np.isfinite(y) & (y > 0)
        fit, fit2 = robust(x, y, good)
        res[key] = dict(fx=float(K[0, 0]), n=int(good.sum()), fit=fit, robust=fit2, n_robust=fit2['n'],
                        xrange=[float(x.min()), float(x.max())],
                        board_clip_fraction={files[i].name: s[2] for i, s in zip(ok, S)}, by_clip={})
        np.savez(OUT / f'percell_{key}.npz', x=x, y=y, clip=cf, frame=fi)
        print(key, res[key]['n'], 'x', np.round(res[key]['xrange'], 3), 'k=%.2f±%.2f x0=%.3f b0=%.2f rms=%.3f' % (fit['k_px_m'], fit['k_se'], fit['x0_inv_m'], fit['b0_px'], fit['rms_px']),
              '| robust k=%.2f±%.2f rms=%.3f n=%d' % (fit2['k_px_m'], fit2['k_se'], fit2['rms_px'], fit2['n']),
              '| board clip median %.2f' % np.median([s[2] for s in S]))
        for name, (lo, hi) in CLIP_CLASSES.items():
            sel = good & (cf >= lo) & (cf < hi)
            _, f2 = robust(x, y, sel)
            if f2 is not None:
                f2['frames'] = int(len(np.unique(fi[sel])))
                print('   %-9s k=%.2f±%.2f x0=%.3f b0=%.2f rms=%.3f n=%d frames=%d x∈[%.2f,%.2f]' % (
                    name, f2['k_px_m'], f2['k_se'], f2['x0_inv_m'], f2['b0_px'], f2['rms_px'], f2['n'], f2['frames'], *f2['x_range']))
            else:
                print('   %-9s too few cells or too narrow a depth range (n=%d)' % (name, sel.sum()))
            res[key]['by_clip'][name] = f2
    a_ = fn['synthetic']['rise_per_diameter']
    for key in res:
        for m in ['fit', 'robust']:
            k = res[key][m]['k_px_m']
            rel = ' F_rel=%.2f' % (1.4 * res['o12'][m]['k_px_m'] / k) if 'o12' in res else ''
            print(key, m, rel, 'F_abs=%.2f' % (25 / (k / a_ / res[key]['fx'] * 1000)))
    json.dump(res, open(OUT / 'percell_fits.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
