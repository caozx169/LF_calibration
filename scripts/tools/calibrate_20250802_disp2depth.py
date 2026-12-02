"""Direct checkerboard disparities versus per-corner central PnP Z, 50 mm groups.

No SL, T, depth projection, field fitting, or production asset writes. Fit each
axis and angular radius independently; retain source image/angular axes for d.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scripts.calibration_validation.common.validate_pnp_sl_reference import clean, pnp


GROUPS=['checkboard_pose1','checkboard_pose2','checkboard_pose3','checkboard_pose6']
CURVES={'H_pm1':(3,5,0,1),'V_pm1':(1,7,1,1),'H_pm2':(2,6,0,2),'V_pm2':(0,8,1,2)}
ALL_CURVES=list(CURVES)+['Cross_pm1','Cross_pm2']
PAGES=np.array([23,32,39,40,41,42,43,50,59])-1
BOARD=np.array([(40.*x,40.*y,0.) for x in range(11) for y in range(8)])


def dump(path,value):
    path.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def grid(points,board_size):
    nr,nc=np.asarray(board_size,dtype=int)-1
    a=np.asarray(points,float)-1
    if a.shape!=(88,2):raise ValueError('Expected88-point grid')
    a=a.reshape(nc,nr,2).transpose(1,0,2)
    if a.shape[:2]==(11,8):a=a.transpose(1,0,2)
    if a.shape!=(8,11,2):raise ValueError('Unexpected rectangular grid')
    return a


def align(candidate,reference):
    variants=[('same',candidate),('rows',candidate[::-1]),('cols',candidate[:,::-1]),('both',candidate[::-1,::-1])]
    ranked=sorted([(float(np.median(np.linalg.norm(a-reference,axis=2))),name,a) for name,a in variants],key=lambda x:x[0])
    best=ranked[0]
    return best[2].transpose(1,0,2).reshape(88,2),dict(symmetry=best[1],median_displacement_px=best[0],next_symmetry_median_px=ranked[1][0])


def make_observations(detection,calibration,center_audit):
    models={g['group']:g for g in calibration['groups']}
    old_centers={f"{f['group']}/{f['processed_stem']}":f for f in center_audit['frames']}
    observations=[]
    for frame in detection['frames']:
        group=frame['group'];key=group+'/'+frame['processed_stem'];model=models[group]
        center_view=frame['views'][4]
        if not center_view['complete_expected_88']:raise ValueError('Accepted center redetection failed: '+key)
        reference=grid(old_centers[key]['points_matlab_xy_1based'],[9,12])
        center,center_info=align(grid(center_view['points_matlab_xy_1based'],center_view['board_size_squares']),reference)
        if center_info['median_displacement_px']>.1:raise ValueError('Center observer changed: '+key)
        reference=center.reshape(11,8,2).transpose(1,0,2)
        step=min(float(np.median(np.linalg.norm(np.diff(reference,axis=a),axis=2))) for a in (0,1))
        points=np.full((9,88,2),np.nan,float);info=[]
        for vi,view in enumerate(frame['views']):
            entry=dict(page_1based=vi+1,complete_expected_88=view['complete_expected_88'],finite_corners=view['finite_corners'])
            if view['complete_expected_88']:
                xy,quality=align(grid(view['points_matlab_xy_1based'],view['board_size_squares']),reference)
                entry.update(quality)
                if quality['median_displacement_px']<.45*step:
                    points[vi]=xy;entry['accepted']=True
                else:entry.update(accepted=False,reason='corner displacement exceeds0.45 of local checker spacing; grid identity uncertain')
            else:entry.update(accepted=False,reason='not complete expected11x8')
            info.append(entry)
        canonical=center.copy();flip=model['source_to_canonical_flip_x_by_frame'][key]
        if flip:canonical[:,0]=1034-canonical[:,0]
        K,D=np.asarray(model['K']),np.asarray(model['D'])
        pose=pnp(BOARD,canonical,K,D)
        common=pnp(BOARD,canonical,np.asarray(calibration['common_K']),np.asarray(calibration['common_D']))
        observations.append(dict(key=key,group=group,source=frame['source_file'],source_bytes=frame['source_bytes'],
            points_source=points,center_canonical=canonical,pnp_Z_mm=pose['xyz'][:,2],common_K_Z_mm=common['xyz'][:,2],
            pnp_rms_px=pose['rms'],source_to_canonical_flip_x=flip,views=info))
    if len(observations)!=56:raise ValueError('Expected56 frames')
    return observations


def curve_data(observations,group,curve,observer='MATLAB',lk_rows=None):
    minus,plus,comp,k=CURVES[curve];data={name:[] for name in ('frame','Z_mm','common_Z_mm','d','d_minus','d_plus','x','y','corner_id')}
    for f in observations:
        if f['group']!=group:continue
        points=f['points_source'] if observer=='MATLAB' else lk_rows.get(f['key'])
        if points is None:continue
        valid=np.isfinite(points[[minus,4,plus]]).all(axis=(0,2))
        if not valid.any():continue
        dm=(points[minus,:,comp]-points[4,:,comp])/(-k)
        dp=(points[plus,:,comp]-points[4,:,comp])/k
        d=(points[plus,:,comp]-points[minus,:,comp])/(2*k)
        if not np.allclose(d[valid],((dm+dp)/2)[valid],atol=1e-12):raise ValueError('Symmetric endpoint normalization failed')
        vals=dict(frame=np.repeat(f['key'],88),Z_mm=f['pnp_Z_mm'],common_Z_mm=f['common_K_Z_mm'],d=d,d_minus=dm,d_plus=dp,
                  x=f['center_canonical'][:,0],y=f['center_canonical'][:,1],corner_id=np.arange(88))
        for name in data:data[name].extend(np.asarray(vals[name])[valid].tolist())
    return {k:np.asarray(v) for k,v in data.items()}


def subset(data,mask):return {k:v[mask] for k,v in data.items()}


def combined_data(horizontal,vertical):
    return {k:np.concatenate([horizontal[k],vertical[k]]) for k in horizontal}


def pairwise_focus_intervals(boots):
    rows=[]
    for a,b in combinations(GROUPS,2):
        qa,qb=boots[a],boots[b]
        if qa is None or qb is None:continue
        n=min(len(qa),len(qb));delta=qa[:n]-qb[:n];ci=np.percentile(delta,[2.5,97.5])
        rows.append(dict(a=a,b=b,inverse_focus_difference_CI95_m_inv=ci.tolist(),CI_excludes_zero=bool(ci[0]>0 or ci[1]<0)))
    return rows


def solve(x,d):
    design=np.c_[x,np.ones(len(x))]
    beta,_,rank,_=np.linalg.lstsq(design,d,rcond=None)
    if rank<2:raise ValueError('Degenerate inverse-depth range')
    return beta


def fit_curve(data,bootstrap,rng,depth_name='Z_mm'):
    frames=np.unique(data['frame'])
    if len(frames)<3:return dict(status='INSUFFICIENT_FRAMES',frames=len(frames)),None
    x=1000/data[depth_name];d=data['d'];A,C=solve(x,d);pred=A*x+C;res=d-pred
    q0=-C/A;z0=1000/q0 if abs(q0)>1e-12 else None
    total=np.sum((d-d.mean())**2)
    rows=[]
    for key in frames:
        test=data['frame']==key;train=~test;a,c=solve(x[train],d[train]);inverse=(d[test]-c)/a
        valid=np.isfinite(inverse)&(inverse>0)
        depth=np.full(test.sum(),np.nan);depth[valid]=1000/inverse[valid]
        delta=depth-data[depth_name][test]
        rows.append(dict(frame=key,mean_PnP_Z_mm=float(data[depth_name][test].mean()),
            median_d=float(np.median(d[test])),mean_inverse_Z_m_inv=float(x[test].mean()),
            mean_x_px=float(data['x'][test].mean()),mean_y_px=float(data['y'][test].mean()),
            points=int(test.sum()),LOO_disparity_rms_px=float(np.sqrt(np.mean((d[test]-(a*x[test]+c))**2))),
            LOO_depth_MAE_mm=float(np.mean(np.abs(delta[valid]))) if valid.any() else None,
            LOO_depth_RMSE_mm=float(np.sqrt(np.mean(delta[valid]**2))) if valid.any() else None,
            LOO_invalid_depths=int((~valid).sum())))
    sufficient=[]
    for key in frames:
        m=data['frame']==key;xx=x[m];dd=d[m]
        sufficient.append([len(xx),xx.sum(),dd.sum(),(xx*xx).sum(),(xx*dd).sum()])
    stats=np.asarray(sufficient);sample=rng.integers(0,len(frames),(bootstrap,len(frames)));s=stats[sample].sum(axis=1)
    n,sx,sd,sxx,sxd=s.T;den=n*sxx-sx*sx
    with np.errstate(invalid='ignore',divide='ignore'):
        ba=(n*sxd-sx*sd)/den;bc=(sd-ba*sx)/n;bq=-bc/ba
    good=np.isfinite(bq)&(np.abs(ba)>1e-9);bq=bq[good]
    ci=np.percentile(bq,[2.5,97.5]) if len(bq) else [np.nan,np.nan]
    zci=[1000/ci[1],1000/ci[0]] if ci[0]>0 else None
    frame_medians=np.array([r['median_d'] for r in rows]);frame_inverse=np.array([r['mean_inverse_Z_m_inv'] for r in rows])
    corr=np.corrcoef(frame_inverse,frame_medians)[0,1]
    return dict(status='OK',frames=len(frames),corners=len(d),A_px_m=float(A),C_px=float(C),
        model='d=A/Z_m+C; Z_mm=1000*A/(d-C); endpoint shift divided by2k',
        zero_disparity_inverse_depth_m_inv=float(q0),zero_disparity_depth_mm=float(z0) if z0 is not None else None,
        bootstrap_inverse_focus_CI95_m_inv=ci.tolist(),bootstrap_positive_focus_fraction=float(np.mean(bq>0)),
        bootstrap_zero_disparity_depth_CI95_mm=zci,bootstrap_valid_resamples=len(bq),
        disparity_rms_px=float(np.sqrt(np.mean(res**2))),R_squared=float(1-np.sum(res**2)/total) if total>0 else None,
        frame_median_R_squared=float(corr*corr),PnP_Z_range_mm=[float(data[depth_name].min()),float(data[depth_name].max())],
        d_range_px=[float(d.min()),float(d.max())],zero_focus_extrapolated=not(data[depth_name].min()<=z0<=data[depth_name].max()) if z0 is not None else True,
        source_d_coef=dict(a_mm=float(A*1000),b_mm=0,c=float(C)),
        model_D_equals_minus_d_coef=dict(a_mm=float(-A*1000),b_mm=0,c=float(-C)),
        left_only_A_C=solve(x,data['d_minus']).tolist(),right_only_A_C=solve(x,data['d_plus']).tolist(),
        LOO_disparity_frame_mean_rms_px=float(np.mean([r['LOO_disparity_rms_px'] for r in rows])),
        LOO_depth_frame_mean_MAE_mm=float(np.mean([r['LOO_depth_MAE_mm'] for r in rows if r['LOO_depth_MAE_mm'] is not None])),
        LOO_total_invalid_depths=sum(r['LOO_invalid_depths'] for r in rows),per_frame=rows),bq


def lk_observations(repo):
    root=repo/'runs/calibration/20261009_historical_corner_expansion';manifest=json.loads((root/'tracking_manifest.json').read_text(encoding='utf-8'));result={}
    for row in manifest:
        if row['dataset']!='20250802':continue
        path=root/'tracking/20250802'/Path(row['cache']).name
        with np.load(path) as z:
            ids=[list(z['pages']).index(p) for p in PAGES]
            result[row['key']]=z['tracked'][:,:,ids].transpose(2,0,1).astype(float)-1
    return result


def self_checks():
    p=np.array([[2.,3.],[4.,5.]]);q=p+[.8,.2];d=q[:,0]-p[:,0]
    flipped=(1034-q[:,0])-(1034-p[:,0]);assert np.allclose(flipped/(-1),d)
    assert np.allclose((p-p),0)
    x=np.linspace(.3,.8,88);known_d=2.7*x-1.4;a,c=solve(x,known_d)
    assert np.allclose([a,c],[2.7,-1.4]) and np.allclose(1000*a/(known_d-c),1000/x)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('runs/calibration/20261113_20250802_disp2depth'))
    parser.add_argument('--bootstrap',type=int,default=600)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(4);self_checks();rng=np.random.default_rng(20261113);repo=Path(__file__).resolve().parents[2]
    calib_path=repo/'docs/calibration/evidence/20261113_20250802_group_calibration/comparison.json'
    calibration=json.loads(calib_path.read_text(encoding='utf-8'))
    center=json.loads((repo/'docs/calibration/evidence/20261112_20250802_checkerboard_audit/matlab_center_detection.json').read_text(encoding='utf-8'))
    detection_path=out/'detections/all_views_detection.json';det=json.loads(detection_path.read_text(encoding='utf-8'))
    observations=make_observations(det,calibration,center)
    np.savez_compressed(out/'observations.npz',keys=np.array([r['key'] for r in observations]),
        corners_source_zero_based=np.stack([r['points_source'] for r in observations]),
        centers_canonical_zero_based=np.stack([r['center_canonical'] for r in observations]),
        PnP_Z_mm=np.stack([r['pnp_Z_mm'] for r in observations]),common_K_PnP_Z_mm=np.stack([r['common_K_Z_mm'] for r in observations]),
        source_to_canonical_flip_x=np.array([r['source_to_canonical_flip_x'] for r in observations]),pages_zero_based=PAGES)
    dump(out/'observation_audit.json',[{k:v for k,v in r.items() if k not in ['points_source','center_canonical','pnp_Z_mm','common_K_Z_mm']} for r in observations])
    result=dict(operation='Direct MATLAB cross-view checker corners plus per-corner central PnP Z; no SL, field or T',
        input_K_calibration=str(calib_path),input_K_calibration_sha256=hashlib.sha256(calib_path.read_bytes()).hexdigest(),
        nominal_board_mm=40,reference='Per-group K/D fixed from preceding central calibration; positive-depth IPPE+LM per frame; axial Z for each corner',
        disparity_convention='Preserve each source stack image and angular coordinates. dH=(x_plus-x_minus)/(2k), dV=(y_plus-y_minus)/(2k); source d, not negated model D. No H/V or group sign mixing.',
        uncertainty=f'{args.bootstrap} whole-frame bootstrap resamples with fixed central K/D/PnP, not corner-independent resampling. Regression-only whole-frame LOO; internal reference agreement, not independent metric accuracy.',
        primary_curve='Cross_pm1: concatenate independent horizontal and vertical symmetric endpoint normalized disparities; H/V remain separately reported',
        limits='Zero disparity is an observed focus indicator, not a direct mechanical focus-ring measurement. Uncorrected field offsets and extraction angular conventions may bias intercepts.',
        frame_count=len(observations),requested_views=len(observations)*9,accepted_views=sum(v.get('accepted',False) for r in observations for v in r['views']),
        groups={},focus_differences={},common_support={},pose3_LK_crosscheck={})
    data_map={};boots={};csv_rows=[]
    for group in GROUPS:
        result['groups'][group]={}
        for curve in CURVES:
            data=curve_data(observations,group,curve);data_map[(group,curve)]=data
        for radius in (1,2):
            data_map[(group,f'Cross_pm{radius}')]=combined_data(data_map[(group,f'H_pm{radius}')],data_map[(group,f'V_pm{radius}')])
        for curve in ALL_CURVES:
            data=data_map[(group,curve)]
            fit,bq=fit_curve(data,args.bootstrap,rng);common,_=fit_curve(data,args.bootstrap,rng,'common_Z_mm')
            fit['common_K_depth_reference_control']=common;result['groups'][group][curve]=fit;boots[(group,curve)]=bq
            np.savez_compressed(out/(group+'__'+curve+'_samples.npz'),**data)
            for row in fit.get('per_frame',[]):csv_rows.append(dict(group=group,curve=curve,**row))
        print(json.dumps(clean(dict(group=group,curves={c:{k:result['groups'][group][c].get(k) for k in ('frames','A_px_m','C_px','zero_disparity_depth_mm','bootstrap_zero_disparity_depth_CI95_mm','disparity_rms_px')} for c in ('Cross_pm1','H_pm1','V_pm1')})),ensure_ascii=False),flush=True)
        coefficients=dict(group=group,primary_curve='Cross_pm1',depth_units='mm',
            disparity_definition='D=-d, d is source angular-step normalized symmetric endpoint shift; direct checkerboard observer only, not fitted network outputs',
            inverse='Z_mm=a/(D-c)-b',image_size_hw=[775,1035],raw_pages_1based=(PAGES+1).tolist(),
            field_offset_applied=False,reference='per-corner central PnP Z with fixed per-group K/D and40mm nominal checker squares',
            observed_PnP_Z_range_mm_by_curve={c:result['groups'][group][c]['PnP_Z_range_mm'] for c in ALL_CURVES},
            curves={c:result['groups'][group][c]['model_D_equals_minus_d_coef'] for c in ALL_CURVES})
        dump(out/(group+'_disp2depth_coefficients.json'),coefficients)
        np.savez_compressed(out/(group+'_disp2depth_coefficients.npz'),curve_names=np.array(ALL_CURVES),
            a_mm=np.array([coefficients['curves'][c]['a_mm'] for c in ALL_CURVES]),b_mm=np.zeros(len(ALL_CURVES)),
            c=np.array([coefficients['curves'][c]['c'] for c in ALL_CURVES]),depth_units=np.array('mm'),
            D_definition=np.array(coefficients['disparity_definition']))
    for curve in ALL_CURVES:
        datasets=[data_map[(g,curve)] for g in GROUPS];counts=[]
        for data in datasets:
            cells=np.clip((data['y']/775*3).astype(int),0,2)*4+np.clip((data['x']/1035*4).astype(int),0,3)
            counts.append([len(np.unique(data['frame'][cells==i])) for i in range(12)])
        common_cells=np.flatnonzero(np.min(counts,axis=0)>=3)
        zlo=max(d['Z_mm'].min() for d in datasets);zhi=min(d['Z_mm'].max() for d in datasets)
        control=dict(normalized_grid=[3,4],minimum_distinct_frames_per_group_cell=3,common_cells_yx=[[int(i//4),int(i%4)] for i in common_cells],
                     common_Z_mm=[float(zlo),float(zhi)],frames_per_cell_by_group=dict(zip(GROUPS,counts)),fits={})
        control_boots={}
        for group,data in zip(GROUPS,datasets):
            cells=np.clip((data['y']/775*3).astype(int),0,2)*4+np.clip((data['x']/1035*4).astype(int),0,3)
            mask=np.isin(cells,common_cells)&(data['Z_mm']>=zlo)&(data['Z_mm']<=zhi)
            control['fits'][group],control_boots[group]=fit_curve(subset(data,mask),args.bootstrap,rng)
        control['focus_differences']=pairwise_focus_intervals(control_boots)
        result['common_support'][curve]=control
        result['focus_differences'][curve]=pairwise_focus_intervals({g:boots[(g,curve)] for g in GROUPS})
    lk=lk_observations(repo)
    lk_data={}
    for curve in CURVES:
        data=curve_data(observations,'checkboard_pose3',curve,'LK',lk);lk_data[curve]=data;result['pose3_LK_crosscheck'][curve],_=fit_curve(data,args.bootstrap,rng)
    for radius in (1,2):
        data=combined_data(lk_data[f'H_pm{radius}'],lk_data[f'V_pm{radius}']);result['pose3_LK_crosscheck'][f'Cross_pm{radius}'],_=fit_curve(data,args.bootstrap,rng)
    dump(out/'disp2depth_comparison.json',result)
    with (out/'per_frame_curve_checks.csv').open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.DictWriter(file,list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
    make_plots(out,result,data_map)
    print(json.dumps(dict(status='COMPLETE',output=str(out),views=result['accepted_views']),ensure_ascii=False),flush=True)


def make_plots(out,result,data_map):
    colors=['#2563eb','#ea580c','#059669','#9333ea'];names=['pose1','pose2','pose3','pose6']
    fig,axes=plt.subplots(2,2,figsize=(12,8.5),layout='constrained')
    for ax,curve in zip(axes.ravel(),CURVES):
        for group,color,name in zip(GROUPS,colors,names):
            fit=result['groups'][group][curve];rows=fit['per_frame'];x=np.array([r['mean_inverse_Z_m_inv'] for r in rows]);y=np.array([r['median_d'] for r in rows])
            ax.scatter(x,y,s=22,color=color,alpha=.7);xx=np.linspace(x.min(),x.max(),100)
            ax.plot(xx,fit['A_px_m']*xx+fit['C_px'],color=color,label=name)
        ax.axhline(0,color='gray',lw=.8);ax.set(title=curve,xlabel='Per-corner PnP inverse depth (1/m)',ylabel='Normalized endpoint disparity (px/step)');ax.grid(alpha=.2);ax.legend()
    fig.suptitle('50mm groups: direct checkerboard disparity vs PnP Z (no field correction)')
    fig.savefig(out/'disparity_inverse_depth.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    x=np.arange(4)
    for ax,curves,title in [(axes[0],['H_pm1','V_pm1'],'Central +/-1'),(axes[1],['H_pm2','V_pm2'],'Central +/-2')]:
        for offset,curve,color,marker in [(-.1,curves[0],'#2563eb','o'),(.1,curves[1],'#ea580c','s')]:
            q=np.array([result['groups'][g][curve]['zero_disparity_inverse_depth_m_inv'] for g in GROUPS]);ci=np.array([result['groups'][g][curve]['bootstrap_inverse_focus_CI95_m_inv'] for g in GROUPS])
            ax.errorbar(x+offset,q,yerr=np.maximum(np.stack([q-ci[:,0],ci[:,1]-q]),0),fmt=marker,color=color,capsize=4,label=curve)
        ax.set(xticks=x,xticklabels=names,ylabel='Inverse zero-disparity distance (1/m)',title=title+'; frame-bootstrap95%');ax.grid(alpha=.2);ax.legend()
    fig.savefig(out/'focus_comparison.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.8),layout='constrained')
    for offset,which,color,marker,label in [(-.1,'full','#2563eb','o','Full available coverage'),
            (.1,'shared','#ea580c','s','Shared XY cells + depth range')]:
        fits=[result['groups'][g]['Cross_pm1'] if which=='full' else result['common_support']['Cross_pm1']['fits'][g] for g in GROUPS]
        z=np.array([f['zero_disparity_depth_mm']/1000 for f in fits]);ci=np.array([f['bootstrap_zero_disparity_depth_CI95_mm'] for f in fits])/1000
        ax.errorbar(x+offset,z,yerr=np.maximum(np.stack([z-ci[:,0],ci[:,1]-z]),0),fmt=marker,color=color,capsize=4,label=label)
        for xx,zz in zip(x+offset,z):ax.annotate(f'{zz:.2f}',(xx,zz),xytext=(-24 if which=='full' else 8,6),textcoords='offset points',color=color,fontsize=10)
    ax.set(xticks=x,xticklabels=names,ylabel='Zero-disparity distance (m)',title='50mm groups: PnP Z + direct corner displacement\nCentral cross +/-1; whole-frame bootstrap95%')
    ax.grid(alpha=.2);ax.legend(loc='lower left')
    fig.savefig(out/'focus_distance_by_support.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
