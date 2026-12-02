"""Report fixed-profile long-range results and an explicitly exploratory circle fit."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    args=p.parse_args();root=args.root
    frames=json.loads((root/'frames.json').read_text(encoding='utf-8'))
    conditions=json.loads((root/'capture_conditions.json').read_text(encoding='utf-8'))
    old=json.loads((root/'calibration_observations_newwhite.json').read_text(encoding='utf-8'))['rows']
    train=[]
    for point in range(1,22):
        rs=[r for r in old if r['point']==point]
        train.append(dict(point=point,z=rs[0]['Z_m'],d=float(np.mean([r['circle_disparity'] for r in rs]))))
    za=np.array([r['z'] for r in train]);da=np.array([r['d'] for r in train])
    a,c=np.linalg.lstsq(np.c_[1/za,np.ones(len(za))],da,rcond=None)[0]
    summary=[]
    for group in sorted({r['group'] for r in frames}):
        rs=[r for r in frames if r['group']==group]
        valid=[r for r in rs if 'model_x_depth_m' in r and np.isfinite(r['model_x_depth_m'])]
        circ=[r for r in rs if r.get('circle_all_views_valid') and 'circle_disparity' in r]
        out=dict(group=group,n=len(rs),model_numeric=len(valid),
                 model_nonpositive=sum(r['model_x_depth_m']<=0 for r in valid),circle_valid=len(circ),
                 anchor_group=rs[0]['anchor_group'],reference_m=rs[0]['reference_m'],reference_kind=rs[0]['reference_kind'],
                 processing_errors=[r.get('processing_error') for r in rs if 'processing_error' in r])
        if out['reference_kind']=='field_shift_reference_pending':
            out['original_reference_annotation']=out['reference_kind']
            out['reference_kind']=conditions['field_reference_kind']
            out['reference_note']=conditions['field_reference_note']
        if valid:
            for source,name in [('model_x_depth_m','model_x'),('model_plain_depth_m','model_plain'),('model_disparity','model_disparity')]:
                v=np.array([r[source] for r in valid])
                out[name+'_mean']=float(np.mean(v));out[name+'_std']=float(np.std(v,ddof=1)) if len(v)>1 else None
            out.update(x_mean=float(np.mean([r['target_full_xy_radius'][0] for r in valid])),
                       y_mean=float(np.mean([r['target_full_xy_radius'][1] for r in valid])),
                       radius_mean=float(np.mean([r['target_full_xy_radius'][2] for r in valid])),
                       saturation_mean=float(np.mean([r['center_roi_sat_fraction'] for r in valid])),
                       roi_mean_dn=float(np.mean([r['center_roi_mean_dn'] for r in valid])))
            if out['reference_kind']=='laser_direct':
                out['model_x_mean_error_m']=out['model_x_mean']-out['reference_m']
                out['model_plain_mean_error_m']=out['model_plain_mean']-out['reference_m']
        if circ:
            d=np.array([r['circle_disparity'] for r in circ]);z=a/(d-c)
            out.update(circle_disparity_mean=float(d.mean()),circle_disparity_std=float(d.std(ddof=1)),
                       circle_linear_extrapolated_mean_m=float(z.mean()),
                       circle_linear_extrapolated_std_m=float(z.std(ddof=1)),
                       circle_lookup_valid=sum(r.get('circle_lookup_depth_m') is not None for r in circ))
        summary.append(out)
    field_comparisons=[]
    for anchor in sorted({r['anchor_group'] for r in summary}):
        rs=[r for r in summary if r['anchor_group']==anchor and r['model_numeric']]
        field_comparisons.append(dict(anchor_group=anchor,anchor_reference_m=rs[0]['reference_m'],
            groups=[r['group'] for r in rs],frame_count=sum(r['n'] for r in rs),
            model_group_mean_span_m=float(np.ptp([r['model_x_mean'] for r in rs])),
            model_nonpositive=sum(r['model_nonpositive'] for r in rs),
            model_disparity_group_mean_span=float(np.ptp([r['model_disparity_mean'] for r in rs])),
            circle_disparity_group_mean_span=float(np.ptp([r['circle_disparity_mean'] for r in rs if r['circle_valid']])),
            interpretation='Output spread across target positions on the same floor seam; not an absolute distance error.'))
    result=dict(protocol='Frozen model and original 01-21 coefficients. No far points fitted. Circle A/Z+C is an additional diagnostic fitted only to 01-21, not a deployed method. User confirms target-only translation along a common floor seam and unchanged camera settings. Shared laser anchors remain approximate longitudinal comparators. Tile estimates are not laser truth.',
                capture_conditions=conditions,field_comparisons=field_comparisons,
                circle_linear_diagnostic=dict(A=float(a),C=float(c),fit_groups=list(range(1,22)),new_white=True),
                groups=summary)
    (root/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    keys=sorted(set().union(*(r.keys() for r in summary)) - {'processing_errors'})
    with (root/'group_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(summary)
    direct=[r for r in summary if r['reference_kind']=='laser_direct' and r['model_numeric']]
    fig,axs=plt.subplots(2,2,figsize=(12,9),layout='constrained')
    ax=axs[0,0];zz=np.array([r['reference_m'] for r in direct])
    ax.plot([24,62],[24,62],'k--',lw=1,label='Identity')
    for key,label,color in [('model_x','Network + x correction','#d65f00'),('model_plain','Network, no x term','#2874a6')]:
        ax.errorbar(zz,[r[key+'_mean'] for r in direct],yerr=[r[key+'_std'] for r in direct],fmt='o-',label=label,color=color,capsize=3)
    ax.set(xlabel='Direct laser reference (m)',ylabel='Predicted depth (m)',title='Frozen calibration: direct-reference groups')
    ax.set_yscale('log')
    ax.legend(fontsize=8);ax.grid(alpha=.2)
    ax=axs[0,1]
    for anchor in sorted({r['anchor_group'] for r in summary}):
        rs=sorted([r for r in summary if r['anchor_group']==anchor and r['model_numeric']],key=lambda r:r['x_mean'])
        if not rs:continue
        ax.plot([r['x_mean'] for r in rs],[r['model_x_mean'] for r in rs],'o-',label=f'Anchor {rs[0]["reference_m"]:.1f} m')
    ax.axvspan(.3362564864439377*716,.49591124338533876*716,color='grey',alpha=.12,label='Original x coverage')
    ax.set(xlabel='Target x in native view (px)',ylabel='Predicted depth (m)',title='Target translation along the same floor seam')
    for r in frames:
        if 'model_x_depth_m' in r:
            ax.scatter(r['target_full_xy_radius'][0],r['model_x_depth_m'],s=8,color='black',alpha=.25)
    ax.set_yscale('symlog',linthresh=60)
    ax.text(.02,.98,'All frame outputs retained, including negative depth',transform=ax.transAxes,va='top',fontsize=7)
    ax.legend(fontsize=7,ncol=2);ax.grid(alpha=.2)
    ax=axs[1,0];u=np.linspace(1/65,1/16,200)
    ax.plot(u,a*u+c,'k--',label='Circle linear fit, groups 01-21')
    ax.scatter(1/za,da,s=20,label='01-21 calibration')
    dc=[r for r in direct if r['circle_valid']]
    ax.errorbar([1/r['reference_m'] for r in dc],[r['circle_disparity_mean'] for r in dc],yerr=[r['circle_disparity_std'] for r in dc],fmt='s',capsize=3,label='New direct laser groups')
    rough=[r for r in summary if r['reference_kind']=='tile_estimate' and r['circle_valid']]
    ax.scatter([1/r['reference_m'] for r in rough],[r['circle_disparity_mean'] for r in rough],marker='x',s=65,label='Tile estimate only')
    ax.set(xlabel='Inverse reference distance (1/m)',ylabel='Circle disparity (px / angular step)',title='Geometry diagnostic, no far-range refit')
    ax.legend(fontsize=7);ax.grid(alpha=.2)
    ax=axs[1,1]
    valid=[r for r in summary if r['model_numeric']]
    ax.bar([r['group'] for r in valid],[100*r['saturation_mean'] for r in valid],color='#ae5678')
    ax.set(xlabel='Capture group',ylabel='Inner ROI saturated pixels (%)',title='Brightness and saturation check')
    ax.set_xticks(range(26,46,2));ax.grid(axis='y',alpha=.2)
    fig.savefig(root/'long_range_summary.png',dpi=160)
    fig.savefig(root/'long_range_summary.pdf')
    for r in summary:
        print(json.dumps(r,allow_nan=False))


if __name__=='__main__':main()
