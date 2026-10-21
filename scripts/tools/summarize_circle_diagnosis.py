"""Summarize fresh observer comparisons; preserve prior calibration outputs."""
from pathlib import Path
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from audit_historical_lidar_circle import fit_metrics

OUT=Path('runs/20261019_circle_disparity/diagnosis')
BASE=OUT.parent/'validated_inner_disk'


def main():
    rows=json.loads((OUT/'current_full21.json').read_text())
    assert [r['point'] for r in rows]==list(range(1,22))
    z=np.array([r['Z_m'] for r in rows]);summary=dict(n_distances=21,frames_per_distance=1,variants={})
    keys=['circle_D','ellipse_D','LK_cross_D','ECC_cross_D','cross_edges_D']
    baseline=np.load(BASE/'disparity_per_frame.npy')[:,0]
    measured=np.array([r['variants']['linear']['circle_D'] for r in rows])
    delta=float(np.max(abs(measured-baseline)))
    assert delta<1e-9,delta
    summary['max_difference_from_previous_first_frame_circle_D']=delta
    output=[]
    for variant in rows[0]['variants']:
        obs=[r['variants'][variant] for r in rows]
        assert all('error' not in r and all(r['circle_valid']) for r in obs)
        fits={}
        for key in keys:
            fits[key]=fit_metrics(z,np.array([r[key] for r in obs]))
            output.append(dict(variant=variant,observer=key,n_distances=21,
                rmse_m=fits[key]['group_holdout_depth_rmse'],mae_m=fits[key]['group_holdout_depth_mae'],
                max_error_m=fits[key]['group_holdout_depth_max'],r2=fits[key]['r2']))
        dc=np.array([r['circle_D'] for r in obs])-baseline
        summary['variants'][variant]=dict(fits=fits,circle_D_change_max=float(np.max(abs(dc))),
            circle_D_change_rms=float(np.sqrt(np.mean(dc**2))))
    summary['reference_range_m']=[float(z.min()),float(z.max())]
    summary['LK_min_common_points']=min(r['variants']['linear']['LK_common_points'] for r in rows)
    summary['ECC_min_correlation']=min(min(r['variants']['linear']['ECC_correlation']) for r in rows)
    summary['linear_inner_crop_max_fraction_ge254']=max(max(r['variants']['linear']['inner_crop_fraction_ge254']) for r in rows)
    summary['method']='Identical first frame at each of 21 distances, nine fixed cross views; D=A/Z+C; hold out entire distance; no depth used for detection.'
    summary['texture_region']='Central square half-width 0.55 inner-circle radius; wholly inside disk, excludes ring and cross arm tips.'
    (OUT/'current_comparison.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    with (OUT/'current_comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
    oldrows=json.loads((OUT/'historical_20251029_observers.json').read_text())
    old=json.loads((OUT/'historical_20251029_comparison.json').read_text())
    oldrows=[r for r in oldrows if r['point'] in old['accepted_points']]
    zo=np.array([r['Z_reference'] for r in oldrows])
    fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    labels=['Circle center','Ellipse center','Cross texture: LK','Cross texture: ECC']
    oldkeys=['circle_D','ellipse_D','LK_D','ECC_D']
    colors=['#1261a0','#e69f00','#d55e00','#009e73']
    for idx,(key,okey,label,color) in enumerate(zip(keys[:4],oldkeys,labels,colors)):
        d=np.array([r['variants']['linear'][key] for r in rows]);fit=summary['variants']['linear']['fits'][key]
        order=np.argsort(z)
        axes[0,0].plot(z[order],d[order],'o-',ms=3,lw=1,color=color,label=label)
        axes[1,0].plot(z[order],(np.array(fit['holdout_depth'])-z)[order],'o-',ms=3,lw=1,color=color,
                       label=f'{label}: {fit["group_holdout_depth_rmse"]:.2f} m')
        do=np.array([r[okey] for r in oldrows]);fo=old['fits'][okey]
        axes[0,1].scatter(zo,do,s=15,color=color,label=label)
        axes[1,1].scatter(zo,np.array(fo['holdout_depth'])-zo,s=15,color=color,
                          label=f'{label}: {fo["group_holdout_depth_rmse"]:.2f} m')
    axes[0,0].set(title='2026-10-19: 21 distances, same RAW frames',xlabel='Laser range (m)',ylabel='Signed D (view px / angular step)')
    axes[0,1].set(title='2025-10-29: 27 / 29 archived acquisitions',xlabel='Projected LiDAR reference depth (m)',ylabel='Signed D (view px / angular step)')
    axes[1,0].set(title='Current: inverse-depth model, distance holdout',xlabel='Held-out laser range (m)',ylabel='Predicted minus reference (m)')
    axes[1,1].set(title='Historical: same model and samples for all observers',xlabel='Held-out projected LiDAR depth (m)',ylabel='Predicted minus reference (m)')
    for ax in axes.ravel():ax.grid(alpha=.2);ax.legend(fontsize=8)
    for ax in axes[1]:ax.axhline(0,color='black',lw=.7)
    fig.savefig(OUT/'observer_comparison.png',dpi=170);plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k!='variants'},indent=2))


if __name__=='__main__':main()
