"""Evaluate angular stride and export a bounded 20m calibration using all local points."""
from pathlib import Path
import json,csv
import numpy as np
from scipy.io import savemat
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from audit_historical_lidar_circle import fit_metrics

ROOT=Path('runs/20261019_circle_disparity')
OUT=ROOT/'angular_stride_probe'


def local_evaluation(z,ds,ids,low=19.,high=21.):
    d=np.median(ds,axis=1);selected=(z>=low)&(z<=high)
    a,c=np.linalg.lstsq(np.c_[1/z[selected],np.ones(selected.sum())],d[selected],rcond=None)[0]
    holdouts=[]
    for i in np.flatnonzero(selected):
        train=selected&(np.arange(len(z))!=i)
        aa,cc=np.linalg.lstsq(np.c_[1/z[train],np.ones(train.sum())],d[train],rcond=None)[0]
        prediction=aa/(ds[i]-cc)
        holdouts.append(dict(point=ids[i],reference_m=float(z[i]),
             training_points=[ids[j] for j in np.flatnonzero(train)],A=float(aa),C=float(cc),
             frame_predictions_m=prediction.tolist(),frame_errors_m=(prediction-z[i]).tolist(),
             median_error_m=float(np.median(prediction)-z[i]),
             interpolation=bool(z[train].min()<z[i]<z[train].max())))
    return dict(A=float(a),C=float(c),calibration_points=[ids[i] for i in np.flatnonzero(selected)],
         calibration_range_m=[float(z[selected].min()),float(z[selected].max())],
         fit_errors_m=(a/(d[selected]-c)-z[selected]).tolist(),heldout=holdouts)


def main():
    source=json.loads((OUT/'results.json').read_text());assert len(source['rows'])==525
    result=dict(groups={},selection_scope='Diagnose 3 angular strides; independent new capture still needed after selecting pipeline.')
    old=json.loads((ROOT/'v5_model_probe/results.json').read_text())
    oldbase={(r['point'],r['repeat']):r['stats']['inner60']['mean'] for r in old['rows'] if r['dataset']=='20261019' and r['variant']=='white320'}
    table=[]
    for k,mode in [(1,'selected_step'),(2,'selected_step'),(3,'selected_step'),(2,'sensor_step'),(3,'sensor_step')]:
        rows=[r for r in source['rows'] if r['stride']==k and r['mode']==mode];assert len(rows)==105
        ids=sorted({r['point'] for r in rows});z=np.array([next(r['Z_m'] for r in rows if r['point']==p) for p in ids])
        ds=np.array([[next(r['stats_sensor_step']['inner60']['mean'] for r in rows if r['point']==p and r['repeat']==rep) for rep in range(1,6)] for p in ids])
        d=np.median(ds,axis=1);fit=fit_metrics(z,d);local=local_evaluation(z,ds,ids)
        if k==1:
            diff=max(abs(r['stats_sensor_step']['inner60']['mean']-oldbase[r['point'],r['repeat']]) for r in rows)
            assert diff<2e-6;result['stride1_parity_max_abs_D']=diff
        std=np.std(ds,axis=1,ddof=1)
        center=next(h for h in local['heldout'] if h['point']==4)
        g=dict(stride=k,mode=mode,points=ids,Z_m=z.tolist(),D=d.tolist(),D_frames=ds.tolist(),repeat_std=std.tolist(),
               repeat_std_median=float(np.median(std)),global_fit=fit,local_19_21=local,
               center_20m_local_holdout_max_abs=float(max(abs(np.array(center['frame_errors_m'])))))
        key=f'stride{k}_{mode}';result['groups'][key]=g
        table.append(dict(stride=k,mode=mode,global_rmse_m=fit['group_holdout_depth_rmse'],r2=fit['r2'],
             normalized_A=fit['a'],repeat_D_std_median=float(np.median(std)),
             center20_local_median_error_m=center['median_error_m'],center20_local_max_abs_m=g['center_20m_local_holdout_max_abs']))
    selected=result['groups']['stride1_selected_step'];lc=selected['local_19_21']
    a,c=lc['A'],lc['C'];calib=dict(version=1,model='V5View81PB',base_checkpoint=source['checkpoint'],
        view_offsets_vu=[[-2,0],[-1,0],[0,-2],[0,-1],[0,0],[0,1],[0,2],[1,0],[2,0]],
        angular_grid=13,angular_stride=1,disparity_units='native view pixels per sensor angular grid step',
        preprocessing='white P99.95; gain floor=0.8*center; /320; native 512x512 translated crop; no spatial resize',
        statistic='Per-frame mean V5 disparity in the 0.6*inner-radius disk; median of 5 frames when available',
        A=float(a),B=0.,C=float(c),forward='D=A/Z+C',inverse='Z=A/(D-C)',
        intended_depth_range_m=[19.5,20.5],calibration_depth_range_m=lc['calibration_range_m'],
        valid_disparity_range=[float(a/20.5+c),float(a/19.5+c)],
        calibration_points=lc['calibration_points'],source='20261019 03/04/05, all 15 frames',
        calibration_points_detail=[dict(point=p,Z_m=selected['Z_m'][p-1],D=selected['D'][p-1]) for p in lc['calibration_points']],
        validation=lc['heldout'],training_errors_m=lc['fit_errors_m'],
        extrapolation='Do not clamp outputs to 20m or to the working interval. Flag outside interval and report unqualified.',
        scope='Local empirical camera/model mapping, not a new optical A estimate; independent 19.5-20.5m captures pending')
    (OUT/'model_20m_calibration.json').write_text(json.dumps(calib,indent=2),encoding='utf-8')
    savemat(OUT/'model_20m_coef.mat',dict(a=a,b=0.,c=c,valid_depth_m=np.array([19.5,20.5])))
    (OUT/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    with (OUT/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    colors=['#157a60','#bf6200','#3c75af']
    for k,color in zip([1,2,3],colors):
        g=result['groups'][f'stride{k}_selected_step'];z=np.array(g['Z_m']);d=np.array(g['D']);fit=g['global_fit'];order=np.argsort(z)
        line=np.linspace(z.min(),z.max(),200)
        axes[0,0].errorbar(z,d,yerr=g['repeat_std'],fmt='o',ms=3,capsize=2,color=color,label=f'Stride {k}; D normalized / {k}')
        axes[0,0].plot(line,fit['a']/line+fit['c'],color=color,lw=1)
        axes[0,1].plot(z[order],(np.array(fit['holdout_depth'])-z)[order],'o-',ms=3,lw=1,color=color,
                       label=f'Stride {k}: RMSE={fit["group_holdout_depth_rmse"]:.3f} m')
        h=next(h for h in g['local_19_21']['heldout'] if h['point']==4)
        axes[1,1].plot(range(1,6),np.array(h['frame_errors_m'])*100,'o-',color=color,label=f'Stride {k}')
    axes[0,0].set(title='Larger angular spacing: same physical disparity units',xlabel='Laser range (m)',ylabel='D (view px / sensor angular step)')
    axes[0,1].set(title='Global inverse-depth fit, leave one distance out',xlabel='Laser range (m)',ylabel='Predicted minus laser (m)');axes[0,1].axhline(0,color='black',lw=.7)
    z=np.array(selected['Z_m']);d=np.array(selected['D']);mask=(z>=19)&(z<=21);line=np.linspace(19.35,20.7,200)
    axes[1,0].scatter(z[mask],d[mask],color=colors[0],label='3 local calibration distances')
    f=selected['global_fit'];axes[1,0].plot(line,f['a']/line+f['c'],color='gray',ls='--',label='Global 21-point fit')
    axes[1,0].plot(line,a/line+c,color=colors[0],label='Local 3-point final fit')
    h=next(h for h in lc['heldout'] if h['point']==4)
    axes[1,0].plot(line,h['A']/line+h['C'],color='tab:orange',ls=':',label='Two anchors; 20.041m excluded')
    axes[1,0].set(title='20m local calibration, original V5 and stride 1',xlabel='Laser range (m)',ylabel='Model disparity (px / step)')
    axes[1,1].axhline(0,color='black',lw=.7);axes[1,1].set_xticks(range(1,6))
    axes[1,1].set(title='20.041m: all 5 frames held out from local fit',xlabel='Repeat',ylabel='Depth error (cm)')
    for ax in axes.ravel():ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(OUT/'angular_stride_and_local_calibration.png',dpi=170);fig.savefig(OUT/'angular_stride_and_local_calibration.pdf');plt.close(fig)
    print(json.dumps(table,indent=2));print('FINAL_LOCAL_COEF',a,c,'train errors',lc['fit_errors_m'])


if __name__=='__main__':main()
