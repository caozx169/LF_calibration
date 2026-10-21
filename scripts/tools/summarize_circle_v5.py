"""Compare unmodified V5 disparity to circle disparity and recorded range."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from PIL import Image
from audit_historical_lidar_circle import fit_metrics

ROOT=Path('runs/20261019_circle_disparity')
OUT=ROOT/'v5_model_probe'


def grouped(rows,region,stat):
    ids=sorted({r['point'] for r in rows});zs=[];ds=[];stds=[];counts=[]
    for p in ids:
        group=[r for r in rows if r['point']==p]
        z=np.array([r['reference_depth_m'] for r in group]);assert np.ptp(z)==0
        d=np.array([r['stats'][region][stat] for r in group])
        zs.append(z[0]);ds.append(np.median(d));stds.append(np.std(d,ddof=1) if len(d)>1 else 0.);counts.append(len(d))
    return dict(points=ids,Z_m=zs,D=ds,repeat_std=stds,n_frames=counts,fit=fit_metrics(np.array(zs),np.array(ds)))


def render_qc(raw):
    for dataset,variant,points,clim in [('20261019','white320',[11,4,15,21],(-.05,.4)),
                                       ('20251029','saved01',[18,15,10,5],(0,1.2))]:
        fig,axes=plt.subplots(2,4,figsize=(12,6),layout='constrained')
        for col,p in enumerate(points):
            row=next(r for r in raw['rows'] if r['dataset']==dataset and r['variant']==variant and r['point']==p and r['repeat']==1)
            disp=np.load(OUT/'review'/row['map']);cx,cy,radius=row['circle_crop_xy_radius']
            preview=np.asarray(Image.open(OUT/'review/previews'/(Path(row['map']).stem+'.png')))
            extent=1.25*radius+12;x0,x1=int(max(0,cx-extent)),int(min(512,cx+extent));y0,y1=int(max(0,cy-extent)),int(min(512,cy+extent))
            axes[0,col].imshow(preview[y0:y1,x0:x1]);axes[0,col].set_title(f'{p:02d}: reference {row["reference_depth_m"]:.3f} m',fontsize=10)
            yy,xx=np.indices(disp.shape);masked=np.where((xx-cx)**2+(yy-cy)**2<(.95*radius)**2,disp,np.nan)
            im=axes[1,col].imshow(masked[y0:y1,x0:x1],cmap='viridis',vmin=clim[0],vmax=clim[1])
            axes[1,col].add_patch(Circle((cx-x0,cy-y0),.6*radius,fill=False,edgecolor='white',linewidth=.7))
            axes[1,col].set_title(f'ROI mean D={row["stats"]["inner60"]["mean"]:.4f}',fontsize=10)
            for ax in axes[:,col]:ax.set_axis_off()
        fig.colorbar(im,ax=axes[1,:].tolist(),shrink=.8,label='V5 disparity (native px / angular step)')
        fig.suptitle(f'{dataset}: native V5 predictions; fixed color scale; green/white circle is the statistics ROI',fontsize=11)
        fig.savefig(OUT/f'{dataset}_prediction_qc.png',dpi=170);plt.close(fig)


def main():
    raw=json.loads((OUT/'results.json').read_text());assert len(raw['rows'])==237
    summary=dict(checkpoint=raw['checkpoint'],model_name=raw['name'],groups={},
                 protocol='D=A/Z+C; median of per-frame ROI statistics for each distance; leave an entire distance out; no finetuning or prior depth coefficient',
                 references='1019: recorded laser range; 1029: archived projected LiDAR depth, not an independent survey')
    csvrows=[]
    for dataset,variant,nframes in [('20261019','raw255',105),('20261019','white320',105),('20251029','saved01',27)]:
        rows=[r for r in raw['rows'] if r['dataset']==dataset and r['variant']==variant]
        assert len(rows)==nframes
        for region in ['inner60','inner80']:
            for stat in ['mean','median']:
                key=f'{dataset}/{variant}/{region}/{stat}';g=grouped(rows,region,stat);summary['groups'][key]=g
                assert g['n_frames']==([5]*21 if dataset=='20261019' else [1]*27)
                for i,p in enumerate(g['points']):
                    f=g['fit'];csvrows.append(dict(dataset=dataset,variant=variant,roi=region,statistic=stat,point=p,
                        reference_m=g['Z_m'][i],D=g['D'][i],repeat_std=g['repeat_std'][i],
                        lodo_depth_m=f['holdout_depth'][i],lodo_error_m=f['holdout_depth'][i]-g['Z_m'][i]))
    current=json.loads((ROOT/'validated_inner_disk/circle_disparity_fit.json').read_text())
    z=np.array(current['distances_m']);d=np.array(current['point_disparity'])
    circle=dict(points=list(range(1,22)),Z_m=z.tolist(),D=d.tolist(),
                repeat_std=np.load(ROOT/'validated_inner_disk/disparity_per_frame.npy').std(1,ddof=1).tolist(),fit=fit_metrics(z,d))
    old=json.loads((ROOT/'diagnosis/historical_20251029_observers.json').read_text())
    old=[r for r in old if 'error' not in r]
    zo=np.array([r['Z_reference'] for r in old]);do=np.array([r['circle_D'] for r in old])
    oldcircle=dict(points=[r['point'] for r in old],Z_m=zo.tolist(),D=do.tolist(),repeat_std=[0.]*27,fit=fit_metrics(zo,do))
    summary['circle_baselines']={'20261019':circle,'20251029':oldcircle}
    primary=summary['groups']['20261019/white320/inner60/mean'];historical=summary['groups']['20251029/saved01/inner60/mean']
    low=max(min(primary['Z_m']),min(historical['Z_m']));high=min(max(primary['Z_m']),max(historical['Z_m']))
    summary['common_range_m']=[low,high];summary['common_range_fits']={}
    for name,g in [('20261019',primary),('20251029',historical)]:
        zz=np.array(g['Z_m']);dd=np.array(g['D']);mask=(zz>=low)&(zz<=high)
        summary['common_range_fits'][name]=dict(n=int(mask.sum()),fit=fit_metrics(zz[mask],dd[mask]))
    # Shared physical slope is a diagnostic hypothesis, with one zero-disparity offset per acquisition.
    zz=np.array(primary['Z_m']+historical['Z_m']);dd=np.array(primary['D']+historical['D'])
    batch=np.r_[np.zeros(len(primary['Z_m']),int),np.ones(len(historical['Z_m']),int)]
    design=np.c_[1/zz,batch==0,batch==1];coef=np.linalg.lstsq(design,dd,rcond=None)[0]
    pred=coef[0]/(dd-coef[1+batch])
    summary['shared_a_diagnostic']=dict(a=float(coef[0]),c_per_dataset=coef[1:].tolist(),
         in_sample_depth_rmse_m=float(np.sqrt(np.mean((pred-zz)**2))),
         scope='Hypothesis only: equal weight per distance, separate offsets, assumes comparable references and physical setup')
    legacy=json.loads((ROOT/'diagnosis/historical_saved_records.json').read_text())['depth_records']
    summary['legacy_sampling_scale_examples']=[]
    for date in ['20250505','20250702']:
        r=next(r for r in legacy if r['date']==date)
        summary['legacy_sampling_scale_examples'].append(dict(date=date,a_saved=r['saved_coefficient']['a'],
            spatial_multiplier=3,angular_multiplier=2,a_divided_by_6=r['saved_coefficient']['a']/6,
            scope='Sampling normalization only, preserving original depth units; old estimator and reference may differ',
            evidence='docs/calibration/evidence/20261009_lf_only_angular_checks/summary.json'))
    (OUT/'model_depth_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    with (OUT/'point_results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(csvrows[0]));w.writeheader();w.writerows(csvrows)

    fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    selections=[[(circle,'Circle center','#3177ae'),
                 (summary['groups']['20261019/raw255/inner60/mean'],'V5 raw / 255','#b35c00'),
                 (primary,'V5 white correction / 320','#098466')],
                [(oldcircle,'Circle center','#3177ae'),(historical,'V5 archived input','#098466')]]
    for col,series in enumerate(selections):
        for g,label,color in series:
            zz=np.array(g['Z_m']);dd=np.array(g['D']);order=np.argsort(zz);f=g['fit'];line=np.linspace(zz.min(),zz.max(),300)
            axes[0,col].errorbar(zz,dd,yerr=g['repeat_std'],fmt='o',ms=4,capsize=2,color=color,
                label=f'{label}: A={f["a"]:.2f}, R2={f["r2"]:.4f}')
            axes[0,col].plot(line,f['a']/line+f['c'],lw=1.3,color=color)
            error=np.array(f['holdout_depth'])-zz
            axes[1,col].plot(zz[order],error[order],'o-',ms=4,lw=1,color=color,
                label=f'{label}: RMSE={f["group_holdout_depth_rmse"]:.3f} m')
        axes[1,col].axhline(0,color='black',lw=.7)
        axes[0,col].set(ylabel='Signed D (native view px / angular step)',xlabel='Reference depth (m)')
        axes[1,col].set(ylabel='Held-out predicted depth minus reference (m)',xlabel='Reference depth (m)')
        for ax in axes[:,col]:ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0,0].set_title('1019 laser: 21 distances, each median of 5 frames')
    axes[0,1].set_title('1029 projected LiDAR: same 27 accepted acquisitions')
    axes[1,0].set_title('1019: leave one full distance group out')
    axes[1,1].set_title('1029: leave one acquisition out')
    fig.savefig(OUT/'model_vs_circle_depth.png',dpi=170);fig.savefig(OUT/'model_vs_circle_depth.pdf');plt.close(fig)
    # Model-only inverse-depth plot directly visualizes the meaning of A.
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for ax,(g,title) in zip(axes,[(primary,'1019 / V5 + white correction'),(historical,'1029 / V5 archived inputs')]):
        zz=np.array(g['Z_m']);dd=np.array(g['D']);f=g['fit'];xx=np.linspace(1/zz.max(),1/zz.min(),300)
        ax.errorbar(1/zz,dd,yerr=g['repeat_std'],fmt='o',ms=4,capsize=2,color='#098466')
        ax.plot(xx,f['a']*xx+f['c'],color='tab:orange',label=f'D = {f["a"]:.4f}/Z {f["c"]:+.4f}')
        ax.set(title=title,xlabel='1 / reference depth (1/m)',ylabel='Model disparity (px / step)');ax.legend();ax.grid(alpha=.2)
    fig.savefig(OUT/'model_disparity_inverse_depth.png',dpi=180);plt.close(fig)
    print('Primary', {k:primary['fit'][k] for k in ['a','c','r2','group_holdout_depth_rmse','group_holdout_depth_max']})
    print('Historical', {k:historical['fit'][k] for k in ['a','c','r2','group_holdout_depth_rmse']})
    print('Common range',summary['common_range_m'],{k:(v['n'],v['fit']['a']) for k,v in summary['common_range_fits'].items()})
    print('Shared A',summary['shared_a_diagnostic'])
    for key,g in summary['groups'].items():print(key,'LOO',g['fit']['group_holdout_depth_rmse'])
    if (OUT/'review').exists():render_qc(raw)


if __name__=='__main__':main()
