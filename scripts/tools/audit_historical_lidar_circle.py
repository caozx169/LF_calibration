"""Read numeric historical calibration records; never execute mutable MATLAB scripts."""
from pathlib import Path
import json
import numpy as np
from scipy.io import loadmat
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path('runs/20261019_circle_disparity/diagnosis')
UV=np.array([[0,-2],[0,-1],[-2,0],[-1,0],[0,0],[1,0],[2,0],[0,1],[0,2]])


def fit_metrics(z,d):
    x=np.c_[1/z,np.ones(len(z))]
    a,c=np.linalg.lstsq(x,d,rcond=None)[0]
    dp=x@[a,c];zp=a/(d-c)
    loo=[]
    # Equal-depth records are held out together, including the duplicate 0702 depth.
    for zi,di in zip(z,d):
        train=~np.isclose(z,zi,rtol=0,atol=1e-9)
        aa,cc=np.linalg.lstsq(x[train],d[train],rcond=None)[0]
        loo.append(aa/(di-cc))
    loo=np.array(loo)
    return dict(a=float(a),c=float(c),r2=float(1-np.sum((d-dp)**2)/np.sum((d-d.mean())**2)),
                disparity_rmse=float(np.sqrt(np.mean((d-dp)**2))),
                train_depth_rmse=float(np.sqrt(np.mean((zp-z)**2))),
                group_holdout_depth_rmse=float(np.sqrt(np.mean((loo-z)**2))),
                group_holdout_depth_mae=float(np.mean(abs(loo-z))),
                group_holdout_depth_max=float(np.max(abs(loo-z))),
                train_depth=zp.tolist(),holdout_depth=loo.tolist())


def plot_historical(ax,row):
    z=np.array(row['z_source_units']);d=np.array(row['D_saved_normalization']);fit=row['fit']
    zz=np.linspace(z.min(),z.max(),200)
    ax.plot(z,d,'o',ms=4,label=f'{len(z)} saved records')
    ax.plot(zz,fit['a']/zz+fit['c'],color='tab:orange',label='Inverse-depth fit: D = a/Z + c')
    ax.set(xlabel='Saved LiDAR-derived depth (source units)',ylabel='D (historical pixel/step convention)',
           title=f'{row["date"]} / {Path(row["source"]).parent.name}: R2={fit["r2"]:.3f}')
    ax.legend(fontsize=8);ax.grid(alpha=.2)


def plot_current_comparison(records):
    base=OUT.parent/'validated_inner_disk'
    source=json.loads((base/'circle_disparity_fit.json').read_text(encoding='utf-8'))
    saved=json.loads((base/'depth_model.json').read_text(encoding='utf-8'))['models']['inverse2']
    z=np.array(source['distances_m']);d=np.array(source['point_disparity'])
    frames=np.load(base/'disparity_per_frame.npy');std=frames.std(axis=1,ddof=1)
    assert frames.shape==(21,5) and np.allclose(d,np.median(frames,axis=1),rtol=0,atol=1e-12)
    a,c=saved['A_px_m_per_step'],saved['C_px_per_step']
    residual=d-(a/z+c)
    assert np.isclose(np.sqrt(np.mean(residual**2)),saved['disparity_rmse_px_per_step'])

    def draw(axes):
        ax,res=axes;zz=np.linspace(z.min(),z.max(),400)
        ax.errorbar(z,d,yerr=std,fmt='o',ms=4.5,capsize=2,color='#176b51',
                    label='21 distances: median of 5 frames; bars = 1 SD')
        ax.plot(zz,a/zz+c,color='tab:orange',lw=1.8,label='Inverse-depth fit: D = a/Z + c')
        ax.text(.97,.95,f'D = {a:.6f}/Z {c:+.6f}',ha='right',va='top',transform=ax.transAxes,fontsize=10)
        ax.set(xlabel='Laser range Z (m)',ylabel='Signed D (view px / angular step)',
               title=f'2026-10-19 / circle centers: R2={saved["disparity_r2"]:.4f}')
        ax.legend(fontsize=8,loc='lower left');ax.grid(alpha=.2)
        order=np.argsort(z)
        res.errorbar(z[order],residual[order],yerr=std[order],fmt='o-',ms=4,capsize=2,lw=1,color='#176b51')
        res.axhline(0,color='black',lw=.8)
        res.set(xlabel='Laser range Z (m)',ylabel='Measured D minus fitted D (px / step)',
                title=f'2026-10-19 / fit residual: RMS={np.sqrt(np.mean(residual**2)):.4f} px / step')
        res.text(.97,.96,'Error bars: 5-frame standard deviation.',ha='right',va='top',transform=res.transAxes,fontsize=8)
        res.grid(alpha=.2)

    fig,axes=plt.subplots(4,2,figsize=(13,16),layout='constrained')
    draw(axes[0])
    for ax,row in zip(axes[1:].ravel(),records):plot_historical(ax,row)
    fig.suptitle('Disparity-depth scatter and inverse-depth curves\nEach panel keeps its own sampling scale and reference; compare within each panel.',fontsize=15)
    fig.savefig(OUT/'historical_and_20261019_depth_curves.png',dpi=180)
    fig.savefig(OUT/'historical_and_20261019_depth_curves.pdf')
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained');draw(axes)
    fig.savefig(OUT/'20261019_scatter_and_curve.png',dpi=180)
    fig.savefig(OUT/'20261019_scatter_and_curve.svg');plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True);result=dict(depth_records=[],pose_records=[])
    fig,axes=plt.subplots(3,2,figsize=(12,12),constrained_layout=True)
    roots=[('20250505','lf/focus1/chosenviews'),('20250624','lf/calibration/center/chosenviews'),
           ('20250624','lf/calibration/center/roi'),('20250702','lf/center/chosenviews'),
           ('20250711','lf/center/roi'),('20251021','lf/center/roi')]
    for ax,(date,sub) in zip(axes.ravel(),roots):
        root=Path('D:/BBNC/Dataset')/date/sub
        data=loadmat(root/'depths.mat',squeeze_me=True,variable_names=['depths','disparities'])
        z=np.array(data['depths'].tolist(),float).reshape(-1);xy=np.stack(data['disparities'])
        # Reproduces the saved coef files; historical nominal +/-1,+/-2 normalization.
        d=np.mean(-xy[:,UV!=0]/UV[UV!=0],axis=1)
        coef=loadmat(root/'coef.mat',squeeze_me=True,variable_names=['a','b','c'])
        fit=fit_metrics(z,d)
        assert abs(fit['a']-float(coef['a']))<1e-4 and abs(fit['c']-float(coef['c']))<1e-5
        row=dict(date=date,source=str(root/'depths.mat'),coefficient_source=str(root/'coef.mat'),
                 n=len(z),z_min=float(z.min()),z_max=float(z.max()),z_source_units=z.tolist(),
                 D_saved_normalization=d.tolist(),displacement_xy=xy.tolist(),
                 center_self_shift_max_px=float(np.max(np.linalg.norm(xy[:,4],axis=1))),
                 center_self_shift_median_px=float(np.median(np.linalg.norm(xy[:,4],axis=1))),
                 saved_coefficient={k:float(coef[k]) for k in ['a','b','c']},fit=fit,
                 reference_note='Saved projected LiDAR depth, native source units; MAT has no unit field. Not independent ground truth.',
                 observer='ROI image registration, as supported by debug_board.m and coefficient replay; not per-view circle-center fitting')
        result['depth_records'].append(row)
        plot_historical(ax,row)
    fig.savefig(OUT/'historical_saved_depth_curves.png',dpi=160);plt.close(fig)
    plot_current_comparison(result['depth_records'])
    for date,scale in [('20250711',3),('20251021',1),('20251029',1)]:
        path=Path('D:/BBNC/Dataset')/date/'lf/calibration/camPose.mat'
        a=loadmat(path,squeeze_me=True,variable_names=['K','T','P','centers_img','centers_lidar'])
        x=np.c_[a['centers_lidar'],np.ones(len(a['centers_lidar']))]@a['P'].T
        xy=x[:,:2]/x[:,2:];err=np.linalg.norm(xy-a['centers_img'],axis=1)
        assert np.allclose(a['P'],a['K']@a['T'][:3],atol=1e-10)
        result['pose_records'].append(dict(date=date,source=str(path),n=len(err),spatial_scale=scale,
            saved_projection_rmse_px=float(np.sqrt(np.mean(err**2))),saved_projection_max_px=float(err.max()),
            equivalent_native_view_rmse_px=float(np.sqrt(np.mean(err**2))/scale),
            errors_px=err.tolist(),observed_xy=a['centers_img'].tolist(),projected_xy=xy.tolist(),
            K=a['K'].tolist(),T=a['T'].tolist(),
            scope='Direct saved P reprojection of all saved center pairs; no distortion/inlier filtering. Diagnostic of saved chain, not cause attribution.'))
    (OUT/'historical_saved_records.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    for r in result['depth_records']:
        print(r['date'],{k: r['fit'][k] for k in ['r2','train_depth_rmse','group_holdout_depth_rmse']},'self',r['center_self_shift_max_px'])
    print('POSE',[(r['date'],r['saved_projection_rmse_px'],r['equivalent_native_view_rmse_px']) for r in result['pose_records']])


if __name__=='__main__':main()
