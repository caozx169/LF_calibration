"""Bounded read-only analysis of saved target measurements; no refit or deployment."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def metrics(values):
    x=np.asarray(values, float)
    return dict(n=len(x), rmse_m=float(np.sqrt(np.mean(x*x))), mae_m=float(np.mean(abs(x))),
                max_abs_m=float(max(abs(x))), within_02_count=int(np.sum(abs(x)<=.2)))


def collect_brightness(args):
    sys.path.insert(0, str(args.viewer_root))
    import cv2
    from measure_20261020_target import TargetMeter, read_mono8
    cv2.setNumThreads(2)
    output=args.root/'research_10_100m'
    rows=read(output/'live_circle_comparison.json')
    meter=TargetMeter(args.root/'calibration_bundle/circle_lookup_newwhite.json')
    cases=[]
    for r in rows:
        target=r.get('circle',r)['target_full_xy_radius']
        cases.append(dict(id=r['id'],source=r['raw'],reference_m=r['laser_m'],target=target,
                          seed_source='new_circle' if 'circle' in r else 'model_seed_for_brightness_only'))
    old=read(args.root/'new/observations.json')['rows']
    for p in [22,23,24]:
        r=next(r for r in old if r['point']==p and r['repeat']==1)
        cases.append(dict(id=f'calibration_test_{p}',source=r['source'],reference_m=r['Z_m'],
                          target=r['circle_full_xy_radius'],seed_source='cached_new_circle'))
    yy,xx=np.indices(meter.mx[4].shape)
    for r in cases:
        raw=read_mono8(Path(r['source']))
        view=cv2.remap(raw.astype(np.float32),meter.mx[4],meter.my[4],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        cx,cy,radius=r['target'];mask=(xx-cx)**2+(yy-cy)**2<(.6*radius)**2
        values=view[mask]
        r.update(roi_p10_p50_p90=np.percentile(values,[10,50,90]).tolist(),
                 roi_above250=float(np.mean(values>250)),roi_at255=float(np.mean(values==255)))
    write(output/'circle_diagnostics.json', cases)
    print('BRIGHTNESS_COMPLETE',len(cases),flush=True)


def pooled_std(groups):
    return float(np.sqrt(sum(np.sum((x-np.mean(x))**2) for x in groups)/sum(len(x)-1 for x in groups)))


def analyze(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=args.root/'research_10_100m'
    live=read(output/'live_circle_comparison.json')
    brightness={r['id']:r for r in read(output/'circle_diagnostics.json')}
    cal=read(args.root/'calibration_bundle/model_mean4_x_oldwhite.json')
    plain=read(args.root/'calibration_bundle/model_mean4_plain_oldwhite.json')
    for r in live:
        r['corrected_disparity']=r['disparity']-cal['Bx']*(r['target_full_xy_radius'][0]/716-.5)
        r['plain_prediction_m']=plain['A']/(r['disparity']-plain['C'])
        r['plain_error_m']=r['plain_prediction_m']-r['laser_m']
        r['roi_at255']=brightness[r['id']]['roi_at255']
    groups=[];disparity_groups=[]
    for z in sorted(set(r['laser_m'] for r in live)):
        rr=[r for r in live if r['laser_m']==z]
        disparity=np.array([r['corrected_disparity'] for r in rr])
        disparity_groups.append(disparity)
        groups.append(dict(laser_m=z,n=len(rr),model_bias_m=float(np.mean([r['error_m'] for r in rr])),
            model_std_m=float(np.std([r['depth_m'] for r in rr],ddof=1)),
            corrected_disparity_std=float(np.std(disparity,ddof=1)),
            circle_valid_count=sum('circle' in r for r in rr),
            circle_bias_m=float(np.mean([r['circle_error_m'] for r in rr if 'circle' in r])),
            mean_saturated_roi_fraction=float(np.mean([r['roi_at255'] for r in rr])),
            target_x_span_px=float(np.ptp([r['target_full_xy_radius'][0] for r in rr]))))
    sigma=pooled_std(disparity_groups)
    budget=[dict(range_m=z,error_budget_m=.01*z,
                 required_disparity_change=cal['A']*(.01*z)/z**2,
                 conditional_std_m=z**2/cal['A']*sigma) for z in [10,20,50,100]]
    predictions=read(args.root/'old/adapted_predictions.json')['rows']
    historical_repeat={}
    for field in ['native','mean4','circle_disparity']:
        grouped=[np.array([r[field] for r in predictions if r['point']==p]) for p in range(1,25)]
        historical_repeat[field]=dict(pooled_std=pooled_std(grouped),median_group_std=float(np.median([np.std(x,ddof=1) for x in grouped])))
    angular=read(args.angular/'comparison.json')['groups']
    angular_summary=[dict(stride=i,normalized_disparity_std_median=angular[f'stride{i}_selected_step']['repeat_std_median'],
                         local_holdout_max_m=angular[f'stride{i}_selected_step']['center_20m_local_holdout_max_abs']) for i in [1,2,3]]
    circle_valid=[r for r in live if 'circle' in r]
    result=dict(scope='Exploratory analysis of frozen outputs and saved RAWs; no new fit or model update',
        goals=dict(dense_depth_range_m=[10,100],desired_100m_error_m=1,realtime_requested=True),
        n_live=len(live),laser_groups=len(groups),live_model=metrics([r['error_m'] for r in live]),
        live_plain_coefficients=metrics([r['plain_error_m'] for r in live]),
        live_circle_valid=metrics([r['circle_error_m'] for r in circle_valid]),
        circle_detection_failures=[dict(id=r['id'],reason=r.get('circle_error')) for r in live if 'circle' not in r],
        circle_success_within_02_over_all=f"{sum(abs(r['circle_error_m'])<=.2 for r in circle_valid)}/{len(live)}",
        groups=groups,pooled_corrected_model_disparity_std=sigma,
        sensitivity_assumption='A is empirical model calibration, not a measured optical baseline. Extrapolate unchanged A and disparity scatter only as a sensitivity scenario; not a 100m accuracy prediction or percentile guarantee.',
        sensitivity_budget=budget,historical_1020_repeat=historical_repeat,angular_1019=angular_summary,
        exposure_us=sorted(set(r['camera_settings']['ExposureTime'] for r in live)),
        capture_to_result_seconds=dict(median=float(np.median([r['elapsed_s'] for r in live])),
             minimum=float(min(r['elapsed_s'] for r in live)),maximum=float(max(r['elapsed_s'] for r in live))),
        saturation_conclusion='Saturation and observer failure co-occur; distance/illumination are confounded. Fixed-scene exposure experiments are required for causal attribution.',
        records=live)
    write(output/'analysis.json',result)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(12,8.5),layout='constrained')
    ax=axes[0,0]
    for field,label,color,marker in [('error_m','V5 + position calibration','#2563d8','o'),('circle_error_m','Circle lookup (14/15 valid)','#d97706','x')]:
        rr=[r for r in live if field in r]
        ax.scatter([r['laser_m'] for r in rr],[r[field]*100 for r in rr],label=label,c=color,marker=marker,s=36)
    ax.axhspan(-20,20,color='#dcfce7',alpha=.5);ax.axhline(0,c='#475569',lw=.7)
    ax.set(xlabel='Laser distance (m)',ylabel='Error (cm)',title='New live captures: fixed calibration, no refit');ax.legend(fontsize=8)
    ax=axes[0,1]
    rr=circle_valid
    ax.scatter([r['roi_at255']*100 for r in rr],[abs(r['circle_error_m'])*100 for r in rr],c=[r['laser_m'] for r in rr],cmap='viridis',s=42)
    ax.set(xlabel='Center-view ROI at 255 DN (%)',ylabel='Absolute circle error (cm)',title='Clipping association; causality not established')
    ax=axes[1,0];ranges=np.linspace(10,100,200)
    ax.plot(ranges,.01*ranges,label='1% distance error budget',c='#15803d')
    ax.plot(ranges,ranges**2/cal['A']*sigma,label='Conditional model scatter',c='#2563d8')
    ax.axvspan(28.55,100,color='#e2e8f0',alpha=.5,label='Beyond measured distance range')
    ax.set(xlabel='Range (m)',ylabel='Depth error / scatter (m)',title='Sensitivity scenario, not measured 100 m accuracy');ax.legend(fontsize=8)
    ax=axes[1,1];x=np.arange(3)
    noise=np.array([r['normalized_disparity_std_median'] for r in angular_summary])
    depth_error=np.array([r['local_holdout_max_m'] for r in angular_summary])
    ax.plot(x,noise/noise[0],'o-',color='#2563d8',label='Normalized-disparity repeat std')
    ax.plot(x,depth_error/depth_error[0],'s-',color='#d97706',label='Local held-out max depth error')
    ax.axhline(1,color='#94a3b8',lw=.8,ls='--')
    ax.set_xticks(x,['stride 1','stride 2','stride 3'])
    ax.set(ylabel='Ratio to stride 1',title='1019: less jitter did not mean less depth error');ax.legend(fontsize=8)
    fig.savefig(output/'long_range_diagnostics.png',dpi=170)
    fig.savefig(output/'long_range_diagnostics.pdf')
    print(json.dumps({k:result[k] for k in ['live_model','live_plain_coefficients','live_circle_valid','pooled_corrected_model_disparity_std','sensitivity_budget','historical_1020_repeat','capture_to_result_seconds']},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--viewer-root',type=Path,default=Path('D:/20261020_viewer'))
    parser.add_argument('--angular',type=Path,default=Path('runs/20261019_circle_disparity/angular_stride_probe'))
    parser.add_argument('--collect-brightness',action='store_true')
    args=parser.parse_args()
    collect_brightness(args) if args.collect_brightness else analyze(args)
