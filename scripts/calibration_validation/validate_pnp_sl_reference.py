"""Whole-frame cross-validation of LF PnP against independent SL observations.

Fits K/D and a rigid SL-to-LF transform on training frames only. PnP uses
nominal board dimensions, never a scale fitted to SL. Test corner orientation
is chosen by fixed training-transform 2D reprojection, never by depth error.
All products go to a separate output directory; no production asset writes.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [clean(v) for v in x]
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x


def dump(p,x):p.write_text(json.dumps(clean(x),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')


def project(xyz,R,t,K,D):
    r=cv2.Rodrigues(R)[0]
    return cv2.projectPoints(np.ascontiguousarray(xyz,dtype=np.float64),r,t,K,D)[0].reshape(-1,2)


def rigid(src,dst):
    s=src.mean(0);d=dst.mean(0)
    u,_,vt=np.linalg.svd((src-s).T@(dst-d))
    R=vt.T@u.T
    if np.linalg.det(R)<0:vt[-1]*=-1;R=vt.T@u.T
    return R,d-R@s


def pnp(board,xy,K,D):
    good=np.isfinite(xy).all(1)
    obj=np.ascontiguousarray(board[good],dtype=np.float64)
    img=np.ascontiguousarray(xy[good],dtype=np.float64)
    ok,rs,ts,_=cv2.solvePnPGeneric(obj,img,K,D,flags=cv2.SOLVEPNP_IPPE)
    if not ok:raise RuntimeError('IPPE failed')
    candidates=[]
    for r,t in zip(rs,ts):
        r,t=cv2.solvePnPRefineLM(obj,img,K,D,r,t)
        R=cv2.Rodrigues(r)[0];t=t.reshape(3)
        xyz=board@R.T+t
        if np.any(xyz[:,2]<=0):continue
        err=np.linalg.norm(project(obj,R,t,K,D)-img,axis=1)
        candidates.append({'R':R,'t':t,'xyz':xyz,'rms':float(np.sqrt(np.mean(err**2)))})
    if not candidates:raise RuntimeError('No positive-depth PnP solution')
    candidates.sort(key=lambda x:x['rms'])
    best=candidates[0]
    best['alternate_rms']=candidates[1]['rms'] if len(candidates)>1 else None
    return best


def calibrate(frames,board,size,mode):
    objects=[];images=[]
    for f in frames:
        good=np.isfinite(f['xy']).all(1)
        objects.append(np.ascontiguousarray(board[good],dtype=np.float32))
        images.append(np.ascontiguousarray(f['xy'][good],dtype=np.float32))
    flags=cv2.CALIB_ZERO_TANGENT_DIST|cv2.CALIB_FIX_K3|cv2.CALIB_USE_LU
    if mode=='pinhole':flags |= cv2.CALIB_FIX_K1|cv2.CALIB_FIX_K2
    rms,K,D,_,_=cv2.calibrateCamera(objects,images,size,None,None,flags=flags,
                                  criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,100,1e-10))
    if not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0:raise RuntimeError('Invalid fitted intrinsics')
    return K,D.reshape(-1),float(rms)


def orientations(f,R,t,K,D):
    choices=[]
    for idx,(label,perm) in enumerate(f['perms']):
        xyz=f['sl_xyz'][perm]*[1,-1,1]
        mask=f['sl_valid'][perm]&np.isfinite(xyz).all(1)&np.isfinite(f['xy']).all(1)
        if mask.sum()<6:continue
        uv=project(xyz[mask],R,t,K,D)
        err=np.linalg.norm(uv-f['xy'][mask],axis=1)
        positive=np.all((xyz[mask]@R.T+t)[:,2]>0)
        choices.append({'index':idx,'label':label,'perm':perm,'xyz':xyz,'mask':mask,
                        'rms':float(np.sqrt(np.mean(err**2))) if positive else float('inf')})
    choices.sort(key=lambda x:x['rms'])
    if not choices or not np.isfinite(choices[0]['rms']):raise RuntimeError('No valid orientation')
    choices[0]['second_rms']=choices[1]['rms'] if len(choices)>1 else None
    return choices[0]


def fit_extrinsic(frames,board,K,D):
    # Initialize solely from one training-frame PnP and four board symmetries.
    first=frames[0];boardpose=pnp(board,first['xy'],K,D)
    starts=[]
    for _,perm in first['perms']:
        xyz=first['sl_xyz'][perm]*[1,-1,1]
        mask=first['sl_valid'][perm]&np.isfinite(xyz).all(1)&np.isfinite(first['xy']).all(1)
        R,t=rigid(xyz[mask],boardpose['xyz'][mask])
        try:cost=np.median([orientations(f,R,t,K,D)['rms'] for f in frames])
        except RuntimeError:continue
        starts.append((cost,R,t))
    _,R,t=min(starts,key=lambda x:x[0])
    previous=None
    for _ in range(8):
        obs=[orientations(f,R,t,K,D) for f in frames]
        assignment=tuple(o['index'] for o in obs)
        obj=np.concatenate([o['xyz'][o['mask']] for o in obs])
        img=np.concatenate([f['xy'][o['mask']] for f,o in zip(frames,obs)])
        ok,r,tnew=cv2.solvePnP(np.ascontiguousarray(obj),np.ascontiguousarray(img),K,D,
                               cv2.Rodrigues(R)[0],t.reshape(3,1),True,flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:raise RuntimeError('Training extrinsic fit failed')
        R=cv2.Rodrigues(r)[0];t=tnew.reshape(3)
        if assignment==previous:break
        previous=assignment
    errors=project(obj,R,t,K,D)-img
    return R,t,{'points':len(obj),'rms_px':float(np.sqrt(np.mean(np.sum(errors**2,axis=1)))),
                'orientation_by_training_key':{f['key']:o['label'] for f,o in zip(frames,obs)},
                'initialization':'only first training frame PnP plus direct SL points, 4 grid symmetries; no stored extrinsic',
                'fit':'six rigid DOF only, all finite directly observed training corners, no scale or test-frame refit'}


def plane(points):
    center=points.mean(0);_,_,vt=np.linalg.svd(points-center,full_matrices=False)
    normal=vt[-1];res=(points-center)@normal
    return center,normal,float(np.sqrt(np.mean(res**2)))


def evaluate(f,board,K,D,R,t,mode,fold):
    pose=pnp(board,f['xy'],K,D)
    o=orientations(f,R,t,K,D)
    m=o['mask'];sl=o['xyz']@R.T+t;lf=pose['xyz']
    dz=lf[m,2]-sl[m,2]
    _,n,flat=plane(sl[m]);normal_error=np.degrees(np.arccos(np.clip(abs(n@pose['R'][:,2]),0,1)))
    uv=project(o['xyz'][m],R,t,K,D);uv_error=np.linalg.norm(uv-f['xy'][m],axis=1)
    record={'key':f['key'],'mode':mode,'fold':fold,'points':int(m.sum()),'sl_detector':f['sl_detector'],
            'mean_sl_z_mm':float(sl[m,2].mean()),'mean_pnp_z_mm':float(lf[m,2].mean()),
            'mean_z_difference_mm':float(dz.mean()),'median_z_difference_mm':float(np.median(dz)),
            'z_mae_mm':float(np.mean(abs(dz))),'z_rmse_mm':float(np.sqrt(np.mean(dz**2))),
            'z_p95_abs_mm':float(np.percentile(abs(dz),95)),
            'relative_mean_z_difference_pct':float(100*dz.mean()/sl[m,2].mean()),
            'plane_normal_difference_deg':float(normal_error),'sl_corner_plane_rms_mm':flat,
            'pnp_reprojection_rms_px':pose['rms'],'pnp_alternate_solution_rms_px':pose['alternate_rms'],
            'sl_to_lf_reprojection_rms_px':float(np.sqrt(np.mean(uv_error**2))),
            'orientation':o['label'],'orientation_best_rms_px':o['rms'],'orientation_second_rms_px':o['second_rms'],
            'center_image_xy_matlab':np.nanmean(f['xy'],axis=0).tolist(),
            'board_tilt_from_optical_axis_deg':float(np.degrees(np.arccos(np.clip(abs(pose['R'][2,2]),0,1))))}
    return record,{'key':f['key'],'valid_mask':m,'pnp_xyz_lf_mm':lf,'sl_xyz_lf_mm':sl,
                   'sl_index_for_lf_corner':o['perm'],'lf_image_xy_matlab':f['xy'],'point_z_difference_mm':np.where(m,lf[:,2]-sl[:,2],np.nan)}


def summarize(rows):
    result={}
    for mode in sorted({r['mode'] for r in rows}):
        rr=[r for r in rows if r['mode']==mode]
        result[mode]={'frames':len(rr),'points':sum(r['points'] for r in rr),
                      'frame_equal_mean_z_bias_mm':float(np.mean([r['mean_z_difference_mm'] for r in rr])),
                      'frame_equal_z_mae_mm':float(np.mean([r['z_mae_mm'] for r in rr])),
                      'frame_median_abs_mean_z_difference_mm':float(np.median([abs(r['mean_z_difference_mm']) for r in rr])),
                      'frame_p95_abs_mean_z_difference_mm':float(np.percentile([abs(r['mean_z_difference_mm']) for r in rr],95)),
                      'median_relative_mean_z_difference_pct':float(np.median([r['relative_mean_z_difference_pct'] for r in rr])),
                      'median_normal_difference_deg':float(np.median([r['plane_normal_difference_deg'] for r in rr])),
                      'median_SL_LF_reprojection_rms_px':float(np.median([r['sl_to_lf_reprojection_rms_px'] for r in rr])),
                      'median_pnp_reprojection_rms_px':float(np.median([r['pnp_reprojection_rms_px'] for r in rr]))}
    return result


def self_check():
    board=np.c_[np.repeat(np.arange(11)*25.,8),np.tile(np.arange(8)*25.,11),np.zeros(88)]
    K=np.array([[4000.,0,510],[0,4010,390],[0,0,1]])
    D=np.array([-.08,.1,0.,0.,0.]);R=cv2.Rodrigues(np.array([.17,-.23,.08]))[0];t=np.array([-100.,-80.,1700.])
    xy=project(board,R,t,K,D);fit=pnp(board,xy,K,D)
    assert np.max(abs(fit['xyz']-(board@R.T+t)))<1e-5
    Rt=cv2.Rodrigues(np.array([.01,.02,-.03]))[0];tt=np.array([40.,-20.,60.])
    ra,ta=rigid(board@R.T+t,(board@R.T+t)@Rt.T+tt)
    assert np.max(abs(ra-Rt))<1e-8 and np.max(abs(ta-tt))<1e-6
    return {'synthetic_planar_PnP_with_distortion':'passed','rigid_SE3_no_scale':'passed'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--observations',type=Path,required=True)
    ap.add_argument('--sl-dir',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--dataset',default='20251222');args=ap.parse_args()
    if args.output.exists() and any(args.output.iterdir()):raise RuntimeError('Use a new empty output directory')
    args.output.mkdir(parents=True,exist_ok=True)
    checks=self_check();start=time.monotonic()
    d=next(x for x in json.loads(args.observations.read_text(encoding='utf8'))['datasets'] if x['dataset']==args.dataset)
    if d['camera']['worldUnits']!='mm':raise RuntimeError('World units must be mm')
    world=np.asarray(d['camera']['worldPointsXY'],dtype=float);board=np.c_[world,np.zeros(len(world))]
    ny=len(np.unique(world[:,1]));nx=len(np.unique(world[:,0]));grid=np.arange(nx*ny).reshape(ny,nx)
    expected=np.c_[np.repeat(np.unique(world[:,0]),ny),np.tile(np.unique(world[:,1]),nx)]
    if not np.array_equal(expected,world):raise RuntimeError('Unexpected MATLAB world-point ordering')
    perms=[('same',grid.ravel(order='F')),('flip_rows',grid[::-1].ravel(order='F')),
           ('flip_cols',grid[:,::-1].ravel(order='F')),('flip_both',grid[::-1,::-1].ravel(order='F'))]
    sl_summary=json.loads((args.sl_dir/'summary.json').read_text(encoding='utf8'))
    slrows={r['key']:r for r in sl_summary['samples']}
    frames=[]
    for p in d['poses']:
        if not p['sourceMappingStatus'].startswith('verified_'):raise RuntimeError('Unverified pose ID')
        name=Path(p['sourceFile']).stem;key='checkerboard/'+name
        path=args.sl_dir/('checkerboard__'+name+'.npz');z=np.load(path)
        xy=np.asarray(p['imagePointsMatlabXY'],dtype=float)
        xy[~np.asarray(p['detectedKeypoints'],dtype=bool)]=np.nan
        frames.append({'key':key,'source':p['sourceFile'],'xy':xy,'sl_xyz':z['xyz_cache_observed'],
                       'sl_valid':z['valid_bilinear_support'],'sl_detector':slrows[key]['detector'],'perms':perms})
    frames.sort(key=lambda f:f['key']);size=tuple(reversed(d['camera']['imageSizeHW']))
    rows=[];models=[]
    for mode in ['radial2','pinhole','storedKD_trainT_diagnostic']:
        for fold in range(5):
            train=[f for i,f in enumerate(frames) if i%5!=fold];test=[f for i,f in enumerate(frames) if i%5==fold]
            if mode=='storedKD_trainT_diagnostic':
                K=np.asarray(d['camera']['K'],float)
                D=np.r_[d['camera']['radialDistortion'],d['camera']['tangentialDistortion'],0.]
                lf_rms=None
            else:
                K,D,lf_rms=calibrate(train,board,size,mode)
            R,t,slfit=fit_extrinsic(train,board,K,D)
            model={'mode':mode,'fold':fold,'K':K,'distortion_opencv_k1k2p1p2k3':D,'SL_reference_to_LF_R':R,'SL_reference_to_LF_t_mm':t,
                   'training_LF_reprojection_rms_px':lf_rms,'training_SL_to_LF':slfit,
                   'train_keys':[f['key'] for f in train],'test_keys':[f['key'] for f in test]}
            assert not set(model['train_keys'])&set(model['test_keys'])
            models.append(model)
            for f in test:
                row,points=evaluate(f,board,K,D,R,t,mode,fold);rows.append(row)
                np.savez_compressed(args.output/f"{mode}__{f['key'].replace('/','__')}.npz",**points)
            dump(args.output/'models.json',models);dump(args.output/'per_frame.json',rows)
            print(mode,'fold',fold,'LFfit',None if lf_rms is None else round(lf_rms,4),'SLfit',round(slfit['rms_px'],4),'test',len(test),flush=True)
    # Existing all-data calibration is only an explicitly labelled diagnostic.
    K=np.asarray(d['camera']['K'],float)
    D=np.r_[d['camera']['radialDistortion'],d['camera']['tangentialDistortion'],0.]
    T=np.asarray(d['savedSLReferenceToLF'],float)
    for f in frames:
        row,_=evaluate(f,board,K,D,T[:3,:3],T[:3,3],'stored_all_data_diagnostic',-1);rows.append(row)
    summary={'dataset':args.dataset,'protocol':'Primary radial2/pinhole modes: 5-fold whole-frame split by sorted source key index mod5; each frame tested once; K/D and rigid T fitted on training frames only. stored* modes are diagnostics with full-data parameters, not fully held-out validation.',
             'reference_independence':'PnP uses known nominal board dimensions and LF pixels only. SL uses directly sampled cached XYZ. Both share physical board; no independent traceable length certification.',
             'pixel_convention':'Keep both K and LF xy in MATLAB 1-based numeric domain; no conversion used for projection/PnP. SL native detector has zero-based pixels only for XYZ sampling.',
             'split_limit':'Frames are held out; near-duplicate physical poses and shared-session systematic errors are not proven independent. This is not cross-session validation.',
             'SL_source':'SDK-filtered cache XYZ; source frame reflection maps (X,Y,1500-nativeZ) to (X,-Y,1500-nativeZ). No metric scale adjustment.',
             'stored_mode_limit':'stored_all_data_diagnostic uses stored K/D and T; storedKD_trainT_diagnostic refits T on training frames only but K/D still include test images. Both diagnostic only, never fully held-out accuracy.',
             'pairing':'4 rectangular-board order symmetries selected by rigid-transform 2D reprojection; test transform fixed from training; no depth-error selection or test ICP',
             'self_checks':checks,'results':summarize(rows),'seconds':time.monotonic()-start}
    dump(args.output/'summary.json',summary);dump(args.output/'per_frame.json',rows)
    with (args.output/'per_frame.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,ax=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
    for mode,color in [('radial2','#2874A6'),('pinhole','#B03A2E')]:
        rr=[r for r in rows if r['mode']==mode]
        ax[0].scatter([r['mean_sl_z_mm'] for r in rr],[r['mean_z_difference_mm'] for r in rr],s=24,label=mode,color=color)
        ax[1].scatter([r['board_tilt_from_optical_axis_deg'] for r in rr],[r['plane_normal_difference_deg'] for r in rr],s=24,label=mode,color=color)
        ax[2].scatter([r['sl_to_lf_reprojection_rms_px'] for r in rr],[r['z_mae_mm'] for r in rr],s=24,label=mode,color=color)
    ax[0].axhline(0,color='gray',lw=.7);ax[0].set(xlabel='SL board mean Z (mm)',ylabel='PnP minus SL mean Z (mm)')
    ax[1].set(xlabel='PnP board tilt (degrees)',ylabel='PnP / SL plane normal difference (degrees)')
    ax[2].set(xlabel='SL to LF reprojection RMS (px)',ylabel='PnP / SL corner Z MAE (mm)')
    for a in ax:a.legend();a.grid(alpha=.2)
    fig.suptitle('1222: whole-frame held-out reference agreement (not absolute accuracy)')
    fig.savefig(args.output/'reference_agreement.png',dpi=170);plt.close(fig)
    print(json.dumps(summary['results']),flush=True)


if __name__=='__main__':main()
