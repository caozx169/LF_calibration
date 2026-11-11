"""Per-cell refit of full-aperture blur growth (tilted boards): per-edge rise from
cv2.estimateChessboardSharpness vs per-corner PnP inverse depth. Run after
measure_mer3_fnumber_blur_growth (reads its corners and fnumber.json).
"""
import numpy as np, cv2, json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scripts.tools.measure_mer3_fnumber_blur_growth import SETS, grid_of, read_raw, view, to8, OFFS, vfit
from scripts.tools.analyze_mer3_angular_mixing import central_pnp
OUT = Path('runs/mer3_7x7_20261110/fnumber_blur_growth')

def cells(args):
    f, key, cr = args
    cv2.setNumThreads(1)
    raw, g = read_raw(f), grid_of(key)
    img = sum(view(raw, g, *OFFS[k], 'G') for k in range(49)) / 49
    _, s = cv2.estimateChessboardSharpness(to8(img), (11, 8), cr.reshape(-1, 1, 2).astype(np.float32))
    return s[:, :3]

def main():
    res = {}
    for key in ['n10', 'o12']:
        c = np.load(OUT / f'corners49_{key}.npy')
        K, D, rms, Z = central_pnp(c)
        d = json.load(open(OUT / 'fnumber.json', encoding='utf-8'))['sets'][key]
        z0 = d['z0_used_m']
        files = sorted(Path('.').glob(SETS[key]['boards']))
        ok = [i for i in range(len(files)) if np.isfinite(c[i, 24]).all()]
        with ProcessPoolExecutor(20) as ex:
            S = list(ex.map(cells, [(str(files[i]), key, c[i, 24]) for i in ok]))
        xs, ys = [], []
        for i, s in zip(ok, S):
            cr = c[i, 24].reshape(-1, 2)
            # inverse depth at cell edge position: inverse-distance weighting of 4 nearest corners
            dd = np.linalg.norm(cr[None] - s[:, None, :2], axis=2)
            nn = np.argsort(dd, 1)[:, :4]
            w = 1 / (np.take_along_axis(dd, nn, 1) + 1e-3)
            iz = (w * (1 / Z[i])[nn]).sum(1) / w.sum(1)
            xs.append(iz - 1 / z0); ys.append(s[:, 2])
        x, y = np.concatenate(xs), np.concatenate(ys)
        good = np.isfinite(y) & (y > 0)
        fit = vfit(x[good], y[good])
        # robust refit: drop >3 MAD residuals
        pred = np.hypot(fit['b0_px'], fit['k_px_m'] * (x - fit['x0_inv_m']))
        r = y - pred; mad = np.median(np.abs(r[good] - np.median(r[good])))
        g2 = good & (np.abs(r) < 4 * 1.4826 * mad)
        fit2 = vfit(x[g2], y[g2])
        res[key] = dict(fx=float(K[0, 0]), n=int(good.sum()), fit=fit, robust=fit2, n_robust=int(g2.sum()),
                        xrange=[float(x.min()), float(x.max())])
        np.savez(OUT / f'percell_{key}.npz', x=x, y=y)
        print(key, res[key]['n'], 'x', np.round(res[key]['xrange'], 3), 'k=%.2f±%.2f x0=%.3f b0=%.2f rms=%.3f' % (fit['k_px_m'], fit['k_se'], fit['x0_inv_m'], fit['b0_px'], fit['rms_px']),
              '| robust k=%.2f±%.2f rms=%.3f n=%d' % (fit2['k_px_m'], fit2['k_se'], fit2['rms_px'], g2.sum()))
    a = json.load(open(OUT / 'fnumber.json', encoding='utf-8'))['synthetic']['rise_per_diameter']
    for key in res:
        for m in ['fit', 'robust']:
            k = res[key][m]['k_px_m']
            print(key, m, 'F_rel=%.2f' % (1.4 * res['o12'][m]['k_px_m'] / k), 'F_abs=%.2f' % (25 / (k / a / res[key]['fx'] * 1000)))
    json.dump(res, open(OUT / 'percell_fits.json', 'w'), indent=1)

if __name__ == '__main__':
    main()
