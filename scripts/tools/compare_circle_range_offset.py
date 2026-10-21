"""Compare laser-reference offsets using existing distance-held-out predictions."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

from explore_circle_21pt_calibration import metrics


def fit_offset(r, d, bounds=None, fixed=0.):
    """Z_image=R_laser+delta; D=A/(R_laser+delta)+B, in native pixels."""
    r, d = np.asarray(r), np.asarray(d)

    def solve(delta):
        x = 1 / (r + delta)
        xc, dc = x-x.mean(), d-d.mean()
        a = np.dot(xc, dc) / np.dot(xc, xc)
        b = d.mean()-a*x.mean()
        residual = a*x+b-d
        return float(np.dot(residual, residual)), float(a), float(b)

    delta = fixed
    if bounds is not None:
        assert min(r)+bounds[0] > 0
        grid = np.linspace(*bounds, 601)
        costs = np.array([solve(v)[0] for v in grid])
        i = int(costs.argmin())
        lo, hi = grid[max(0, i-1)], grid[min(len(grid)-1, i+1)]
        result = minimize_scalar(lambda v: solve(v)[0], bounds=(lo, hi), method='bounded',
                                 options={'xatol': 1e-9})
        choices = [bounds[0], bounds[1], result.x]
        if bounds[0] <= 0 <= bounds[1]:
            choices.append(0.)
        delta = min(choices, key=lambda v: solve(v)[0])
    sse, a, b = solve(delta)
    assert a > 0
    return dict(A=a, disparity_intercept_B=b, range_offset_delta_m=float(delta),
                disparity_sse=sse, offset_bounds_m=bounds,
                at_bound=bool(bounds is not None and min(abs(delta-v) for v in bounds) < 1e-5))


def predict(d, fit):
    return fit['A']/(np.asarray(d)-fit['disparity_intercept_B'])-fit['range_offset_delta_m']


def point_arrays(rows, mode):
    points = sorted({p['point'] for p in rows})
    assert points == list(range(1, 22))
    for point in points:
        assert sorted(p['repeat'] for p in rows if p['point'] == point) == list(range(1, 6))
    r = np.array([next(p['Z_m'] for p in rows if p['point'] == i) for i in points])
    d = np.array([np.median([p[mode] for p in rows if p['point'] == i]) for i in points])
    return r, d


VARIANTS = {'zero': None, 'fit_pm_0p1m': [-.1, .1], 'fit_pm_0p5m': [-.5, .5],
            'fit_pm_1m': [-1., 1.], 'fit_wide': [-10., 50.]}


def evaluate(cases, mode):
    out = {}
    for name, bounds in VARIANTS.items():
        fits, points, frames = [], [], []
        for case in cases:
            r, d = point_arrays(case['predictions'], mode)
            train = np.array(case['train_points'])-1
            held = np.array(case['heldout_points'])-1
            assert set(train).isdisjoint(held) and len(train)+len(held) == 21
            fit = fit_offset(r[train], d[train], bounds)
            fits.append(dict(fold=case['group'], train_points=case['train_points'],
                             heldout_points=case['heldout_points'], **fit))
            for i in held:
                pred = float(predict(d[i], fit))
                points.append(dict(point=int(i+1), R_m=float(r[i]), prediction_m=pred, error_m=pred-r[i]))
            for row in case['predictions']:
                if row['point'] in case['heldout_points']:
                    pred = float(predict(row[mode], fit))
                    frames.append(dict(point=row['point'], repeat=row['repeat'], R_m=row['Z_m'],
                                       prediction_m=pred, error_m=pred-row['Z_m']))
        offsets = np.array([f['range_offset_delta_m'] for f in fits])
        out[name] = dict(fits=fits, point_evaluations=points, frame_evaluations=frames,
                         point_metrics=metrics([v['error_m'] for v in points]),
                         frame_metrics=metrics([v['error_m'] for v in frames]),
                         point04_frame_metrics=metrics([v['error_m'] for v in frames if v['point']==4]),
                         near_frame_metrics=metrics([v['error_m'] for v in frames if v['point'] in [3,4,5]]),
                         offset_min_m=float(min(offsets)), offset_median_m=float(np.median(offsets)),
                         offset_max_m=float(max(offsets)), bound_hits=sum(f['at_bound'] for f in fits))
    return out


def cases_from_phase(data):
    return [dict(group=run['group'], predictions=run['predictions'],
                 train_points=run['evaluations']['mean4'][0]['train_points'],
                 heldout_points=run['evaluations']['mean4'][0]['heldout_points'])
            for run in data['runs'] if str(run['group']).isdigit()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    args = ap.parse_args()
    root = args.root
    phase = json.loads((root/'phase_averaging.json').read_text())
    datasets = {'threefold': phase,
                'lodo': json.loads((root/'lodo_phase_averaging.json').read_text()),
                'band': json.loads((root/'phase_averaging_band.json').read_text())}
    output = dict(formula='D=A/(R+delta)+B; R=A/(D-B)-delta; Z_image=R+delta',
                  units='R and delta: m; D and B: native disparity pixels per angular step',
                  protocol='Same saved neural predictions and distance splits. Fit A, B, delta only on '
                           'training distances, one median of five frames per distance. Minimize disparity '
                           'SSE. Bounds are sensitivity experiments, not measured mechanical dimensions. '
                           'Neural training used zero-offset laser labels; this is post-hoc recalibration.',
                  experiments={})
    for name, data in datasets.items():
        output['experiments'][name] = evaluate(cases_from_phase(data), 'mean4')
        old = data['comparison']['adapted']['mean4']['point_metrics']['rmse_m']
        new = output['experiments'][name]['zero']['point_metrics']['rmse_m']
        assert abs(old-new) < 1e-10, (name, old, new)
    base = next(r for r in phase['runs'] if r['group']=='baseline')
    base_cases = [dict(group=i, predictions=base['predictions'], heldout_points=[i],
                       train_points=[p for p in range(1,22) if p != i]) for i in range(1,22)]
    output['experiments']['original_v5_lodo'] = evaluate(base_cases, 'native')

    final = next(r for r in phase['runs'] if r['group']=='final')
    r, d = point_arrays(final['predictions'], 'mean4')
    output['all21_training_only'] = {}
    for name, bounds in VARIANTS.items():
        fit = fit_offset(r, d, bounds)
        fit['training_metrics'] = metrics(predict(d,fit)-r)
        output['all21_training_only'][name] = fit

    # Separate physical circle observer: it has never been trained with zero-offset labels.
    circle = np.load(root.parent/'validated_inner_disk/disparity_per_frame.npy')
    circle_rows = [dict(point=i+1,repeat=j+1,Z_m=float(r[i]),circle=float(circle[i,j]))
                   for i in range(21) for j in range(5)]
    output['experiments']['circle_lodo'] = evaluate(
        [dict(c,predictions=circle_rows) for c in base_cases], 'circle')
    output['circle_all21_fit'] = {name: fit_offset(r,np.median(circle,axis=1),bounds)
                                for name,bounds in VARIANTS.items()}

    # How distinguishable are different distance offsets after refitting A and B?
    grid = np.linspace(-2., 2., 401)
    profile = [fit_offset(r,d,fixed=float(delta)) for delta in grid]
    output['final_offset_profile'] = [dict(delta_m=f['range_offset_delta_m'],
        disparity_sse=f['disparity_sse'], A=f['A'], B=f['disparity_intercept_B']) for f in profile]
    zero = output['all21_training_only']['zero']
    output['fixed_offset_sensitivity'] = []
    for delta in [-.5,-.1,.1,.5]:
        fit = fit_offset(r,d,fixed=delta)
        near_r = np.linspace(19.5,20.5,101)
        zero_d = zero['A']/near_r+zero['disparity_intercept_B']
        output['fixed_offset_sensitivity'].append(dict(delta_m=delta,
            max_change_in_predicted_laser_range_19p5_to_20p5_m=float(max(abs(predict(zero_d,fit)-near_r)))))
    (root/'range_offset_comparison.json').write_text(json.dumps(output,indent=2,allow_nan=False),encoding='utf-8')

    fig, ax = plt.subplots(1,3,figsize=(15,4.4),constrained_layout=True)
    colors = {'zero':'#1764ab','fit_pm_0p5m':'#c89527','fit_wide':'#bd493a'}
    labels = {'zero':'No distance offset', 'fit_pm_0p5m':'Offset bounded to +/- 0.5 m',
              'fit_wide':'Fitted distance offset'}
    order = np.argsort(r)
    for name, color in colors.items():
        entries = output['experiments']['lodo'][name]['point_evaluations']
        err = np.array([next(e['error_m'] for e in entries if e['point']==p) for p in range(1,22)])
        ax[0].plot(r[order],err[order],'o-',color=color,ms=3,lw=1,label=labels[name])
    for y in [-.2,.2]: ax[0].axhline(y,color='gray',ls='--',lw=.8)
    ax[0].set(title='Adapted V5 + mean4: leave one distance out',xlabel='Laser distance (m)',ylabel='Predicted - laser (m)')
    ax[0].legend(fontsize=8)
    ax[1].plot(grid,[f['disparity_sse']/zero['disparity_sse'] for f in profile])
    ax[1].axvline(0,color='gray',ls='--'); ax[1].axvspan(-.1,.1,color='gray',alpha=.1)
    ax[1].set(title='All-21 training fit: refit A and B at each offset',xlabel='Assumed distance offset delta (m)',ylabel='Disparity SSE / zero-offset SSE')
    offsets = [f['range_offset_delta_m'] for f in output['experiments']['lodo']['fit_wide']['fits']]
    held_r = [r[f['heldout_points'][0]-1] for f in output['experiments']['lodo']['fit_wide']['fits']]
    ax[2].scatter(held_r,offsets,s=25)
    ax[2].axhline(0,color='gray',ls='--')
    ax[2].set(title='Offset estimated independently in each fold',xlabel='Held-out laser distance (m)',ylabel='Fitted delta (m)')
    for a in ax: a.grid(alpha=.15)
    fig.savefig(root/'range_offset_comparison.png',dpi=180)
    fig.savefig(root/'range_offset_comparison.pdf')
    plt.close(fig)
    cv = output['experiments']['lodo']
    band = output['experiments']['band']
    best = output['all21_training_only']['fit_wide']
    lines=['# 激光测距参考点偏移：补充对照', '',
           '加入距离偏移有小幅收益，但当前拟合值只能视为经验曲线参数，不能当作参考点间距的物理测量。', '',
           '`R` 是激光读数，`delta` 是成像物距减去激光读数；`B` 是视差零点，等于原两参数文件中的 `C`。',
           '`Z_image = R + delta`，`D = A / (R + delta) + B`，预测激光读数时 `R = A / (D - B) - delta`。', '',
           f"当前微调模型 mean4 的 21 点留一距离 RMSE：{cv['zero']['point_metrics']['rmse_m']:.4f} → "
           f"{cv['fit_wide']['point_metrics']['rmse_m']:.4f} m。20.041 m 五帧最大误差："
           f"{cv['zero']['point04_frame_metrics']['max_abs_m']:.4f} → {cv['fit_wide']['point04_frame_metrics']['max_abs_m']:.4f} m。", '',
           f"19.437、20.041、20.632 m 三个距离全部留出时，15 帧最大误差："
           f"{band['zero']['near_frame_metrics']['max_abs_m']:.4f} → {band['fit_wide']['near_frame_metrics']['max_abs_m']:.4f} m。", '',
           f"全量 21 点拟合 delta = {best['range_offset_delta_m']:.4f} m；留一距离各折为 "
           f"{cv['fit_wide']['offset_min_m']:.4f} 到 {cv['fit_wide']['offset_max_m']:.4f} m。"
           '这说明三个参数存在耦合，也可能在补偿网络视差的系统偏差。厘米级真实偏移应通过装置位置与测距仪基准设置另行核实。', '',
           '现有网络使用零距离偏移的激光标签训练；本次复用各折已保存的网络输出，只重新拟合换算曲线。'
           '每折的曲线参数均仅用该折训练距离求得。未更改现有 checkpoint、推理脚本和推荐参数。', '',
           '若验收需要相机参考点到目标的距离，需要先约定参考点；当前误差评估对象仍是激光读数。'
           '不能在现有已拟合激光读数的输出上随意再减一次 offset。', '',
           '## Detailed results', '', output['formula'], '', output['protocol'], '',
           '| Protocol | Offset model | Point RMSE (m) | Frame RMSE (m) | 20.041 m frame max (m) | Near-20 m frame max (m) | Fitted delta min / median / max (m) |',
           '|---|---|---:|---:|---:|---:|---|']
    for protocol, variants in output['experiments'].items():
        for name, result in variants.items():
            lines.append(f"| {protocol} | {name} | {result['point_metrics']['rmse_m']:.6f} | "
                         f"{result['frame_metrics']['rmse_m']:.6f} | {result['point04_frame_metrics']['max_abs_m']:.6f} | "
                         f"{result['near_frame_metrics']['max_abs_m']:.6f} | "
                         f"{result['offset_min_m']:.4f} / {result['offset_median_m']:.4f} / {result['offset_max_m']:.4f} |")
    lines += ['', 'The fitted offset is an effective curve parameter, not an independent measurement of the camera principal plane.',
              'The existing candidate/calibration files are unchanged. All-21 fit metrics are training residuals.',
              'Near-20 m means the three measured distances 19.437, 20.041 and 20.632 m, five frames each.',
              'The three zero-offset validation baselines reproduced the saved results to better than 1e-10 m RMSE.',
              '', '![Comparison](range_offset_comparison.png)', '']
    (root/'RANGE_OFFSET_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines[:4]+lines[6:-7]))
    print('All-21 training:',json.dumps(output['all21_training_only']))
    print('Fixed-offset sensitivity:',json.dumps(output['fixed_offset_sensitivity']))


if __name__ == '__main__':
    main()
