"""Full-range calibration comparisons with distance-grouped predictions."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares, isotonic_regression


def metrics(e):
    e = np.asarray(e)
    return dict(n=len(e), rmse_m=float(np.sqrt(np.mean(e**2))), mae_m=float(np.mean(abs(e))),
                max_abs_m=float(max(abs(e))), within_02_fraction=float(np.mean(abs(e) <= .2)))


def predictor(x, z, kind, alpha=0):
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    if kind == 'inverse2':
        a, c = np.linalg.lstsq(np.c_[1/z, np.ones(len(z))], x[:, 0], rcond=None)[0]
        return lambda d: a/(np.asarray(d)[..., 0]-c)
    if kind == 'huber_inverse2':
        init = np.linalg.lstsq(np.c_[1/z, np.ones(len(z))], x[:, 0], rcond=None)[0]
        a, c = least_squares(lambda v: v[0]/z+v[1]-x[:, 0], init, loss='huber', f_scale=.002).x
        return lambda d: a/(np.asarray(d)[..., 0]-c)
    if kind in ['depth_nls2', 'depth_huber2']:
        init = np.linalg.lstsq(np.c_[1/z, np.ones(len(z))], x[:, 0], rcond=None)[0]
        a, c = least_squares(lambda v: v[0]/(x[:, 0]-v[1])-z, init,
                             bounds=([.001, -10], [1000, float(min(x[:, 0])-1e-6)]),
                             loss='huber' if kind=='depth_huber2' else 'linear', f_scale=.2).x
        return lambda d: a/(np.asarray(d)[..., 0]-c)
    if kind == 'shifted_inverse3':
        init = np.linalg.lstsq(np.c_[1/z, np.ones(len(z))], x[:, 0], rcond=None)[0]
        a, b, c = least_squares(lambda v: v[0]/(z-v[1])+v[2]-x[:, 0], [init[0], 0, init[1]],
                                bounds=([.001, -50, -10], [1000, 10, 10]), max_nfev=1000).x
        return lambda d: b+a/(np.asarray(d)[..., 0]-c)
    if kind.startswith('invz_poly'):
        poly = np.polynomial.Polynomial.fit(x[:, 0], 1/z, int(kind[-1]))
        return lambda d: 1/poly(np.asarray(d)[..., 0])
    if kind == 'isotonic_pchip':
        order = np.argsort(x[:, 0]); dx = x[order, 0]
        # Merge identical inputs, then enforce increasing inverse range.
        ux = np.unique(dx)
        yz = np.array([np.mean((1/z[order])[dx == u]) for u in ux])
        yz = isotonic_regression(yz, increasing=True).x
        curve = PchipInterpolator(ux, yz, extrapolate=True)
        return lambda d: 1/curve(np.asarray(d)[..., 0])
    if kind == 'ridge':
        mean, scale = x.mean(0), x.std(0)
        scale = np.maximum(scale, 1e-8)
        design = np.c_[(x-mean)/scale, np.ones(len(x))]
        penalty = np.eye(design.shape[1])*alpha; penalty[-1, -1] = 0
        coeff = np.linalg.lstsq(design.T@design+penalty, design.T@(1/z), rcond=None)[0]
        return lambda d: 1/(np.c_[(np.asarray(d)-mean)/scale, np.ones(len(d))]@coeff)
    raise ValueError(kind)


def evaluate(x, z, kind, mode, alpha=0):
    if x.ndim == 1:
        x = x[:, None]
    groups = ([np.array([i]) for i in range(len(z))] if mode == 'lodo'
              else [np.argsort(z)[f::3] for f in range(3)])
    pred = np.zeros(len(z)); extrap = np.zeros(len(z), bool)
    frame_pred = []
    for held in groups:
        train = np.setdiff1d(np.arange(len(z)), held)
        f = predictor(x[train], z[train], kind, alpha)
        pred[held] = f(x[held])
        extrap[held] = (x[held, 0] < min(x[train, 0])) | (x[held, 0] > max(x[train, 0]))
    err = pred-z
    return dict(metrics=metrics(err), internal_metrics=metrics(err[~extrap]),
                errors_m=err.tolist(), predictions_m=pred.tolist(), extrapolated=extrap.tolist(),
                point04_error_m=float(err[3]), nearby_errors_m={str(i+1): float(err[i]) for i in [2, 3, 4]})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--base', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True); args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = json.loads((args.base/'angular_stride_probe/results.json').read_text())['rows']
    points = list(range(1, 22))
    z = np.array([next(r['Z_m'] for r in source if r['point'] == p) for p in points])
    features = {}; repeats = {}
    for stride, mode in [(1, 'selected_step'), (2, 'selected_step'), (3, 'selected_step'), (2, 'sensor_step'), (3, 'sensor_step')]:
        rows = [r for r in source if r['stride'] == stride and r['mode'] == mode]
        for roi in ['inner60', 'inner80']:
            for stat in ['mean', 'median']:
                name = f's{stride}_{mode}_{roi}_{stat}'
                frames = np.array([[next(r['stats_sensor_step'][roi][stat] for r in rows if r['point']==p and r['repeat']==rep)
                                    for rep in range(1, 6)] for p in points])
                features[name] = np.median(frames, 1); repeats[name] = frames
    circle = np.load(args.base/'validated_inner_disk/disparity_per_frame.npy')
    features['circle'] = np.median(circle, 1); repeats['circle'] = circle
    results = dict(points=points, Z_m=z.tolist(), protocol='All 21 distances; median of five frame estimates per distance. '
                   'Complete distance-group leave-one-out and three-fold validation. Exploratory model comparison, not new physical test data.',
                   features={k: v.tolist() for k, v in features.items()}, experiments=[])
    kinds = ['inverse2', 'huber_inverse2', 'shifted_inverse3', 'invz_poly1', 'invz_poly2', 'invz_poly3', 'isotonic_pchip']
    for name, x in features.items():
        for kind in kinds:
            row = dict(name=name, calibration=kind)
            for mode in ['lodo', 'threefold']:
                row[mode] = evaluate(x, z, kind, mode)
            # Repeat frames receive the same training-distance calibration, with own held-out prediction.
            errs = []
            for i in range(21):
                train = np.arange(21) != i
                pred = predictor(x[train], z[train], kind)(repeats[name][i, :, None])
                errs.extend((pred-z[i]).tolist())
            row['frame_lodo_metrics'] = metrics(errs)
            results['experiments'].append(row)
    s1 = 's1_selected_step_inner60_mean'; s2 = 's2_selected_step_inner60_mean'; s3 = 's3_selected_step_inner60_mean'
    ensembles = dict(stride12=[s1, s2], stride123=[s1, s2, s3],
                     roi60_80=[s1, 's1_selected_step_inner80_mean'],
                     network_circle=[s1, 'circle'])
    for name, columns in ensembles.items():
        x = np.stack([features[k] for k in columns], 1)
        for alpha in [0., .01, .1, 1., 10.]:
            results['experiments'].append(dict(name=name, columns=columns, calibration='ridge', alpha=alpha,
                lodo=evaluate(x, z, 'ridge', 'lodo', alpha), threefold=evaluate(x, z, 'ridge', 'threefold', alpha)))
    (args.out/'calibration_sweep.json').write_text(json.dumps(results, indent=2, allow_nan=False), encoding='utf-8')
    top = sorted(results['experiments'], key=lambda r: r['threefold']['metrics']['rmse_m'])
    for r in top[:15]:
        print(r['name'], r['calibration'], r.get('alpha', ''),
              '3fold', r['threefold']['metrics'], 'LODO', r['lodo']['metrics'], 'p04', r['threefold']['point04_error_m'])


if __name__ == '__main__':
    main()
