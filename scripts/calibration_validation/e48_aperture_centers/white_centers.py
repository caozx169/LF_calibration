"""Same-cell production/continuous/integrated centers across five apertures.

Candidates are fixed using White only. Full grids retain the existing source
index domain and YX0 convention. Neither original nor production is written.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_limits

from configs.contracts import load_config,raw_asset_paths
from algorithms.raw_calib.mla_grid_components import ncc_map,refine_indexed_circles,fit_indexed_affine,affine_grid_yx0
from algorithms.raw_calib.mla_continuous import subpixel_ncc_peak,continuous_circle
from scripts.calibration_validation.e44_mla_local_joint.mla_local_template_e44 import basis_matrix,fit as fit_local,predict_grid
from scripts.calibration_validation.common.mla_local_refine_e40 import dump,csvwrite,q


ROOT=Path('runs/calibration/20261015_aperture_centers')
RAW=Path('runs/mars65_20261015_apertures/source_raw')
STOPS=[2.8,4.,5.6,8.,16.]
METHODS=['production_circle','continuous_circle','integrated_pupil']
NAMES=['ideal_current','F28_circle_affine','F4_circle_affine','F4_pupil_affine','F56_pupil_affine','F4_pupil_local']


def sample_rc(shape,ny,nx):
    rows=np.rint(np.linspace(8,shape[0]-9,ny)).astype(int)
    cols=np.rint(np.linspace(8,shape[1]-9,nx)).astype(int)
    rr,cc=np.meshgrid(rows,cols,indexing='ij')
    return np.c_[rr.ravel(),cc.ravel()]


def pupil_fit(image,seed,n):
    coarse=np.rint(seed).astype(int);x,y=coarse
    patch=np.asarray(image[y-4:y+5,x-4:x+5],float)
    result=dict(xy=np.full(2,np.nan),valid=False,bound=False,rms=np.nan)
    contrast=float(np.ptp(patch))
    if patch.shape!=(9,9) or contrast<2 or patch.max()>=254.99:return result
    target=((patch-patch.min())/contrast).ravel()
    yy,xx=np.mgrid[-4:5,-4:5];sub=(np.arange(4)+.5)/4-.5
    qy,qx=np.meshgrid(sub,sub,indexing='ij')
    sx=xx.ravel()[:,None]+qx.ravel();sy=yy.ravel()[:,None]+qy.ravel()
    expected=25.2/(2*n);seedlocal=seed-coarse
    def solve(p):
        dx=sx-p[0];dy=sy-p[1]
        pupil=expit((p[2]-np.sqrt(dx*dx+dy*dy+1e-12))/p[3])
        design=np.c_[pupil.mean(1),(pupil*dx/max(expected,1)).mean(1),
                     (pupil*dy/max(expected,1)).mean(1),np.ones(len(target))]
        photo=np.linalg.lstsq(design,target,rcond=None)[0]
        return design@photo-target,photo
    fit=least_squares(lambda p:solve(p)[0],np.r_[seedlocal,min(expected,4.6),.25],
                      bounds=(np.r_[seedlocal-1.2,max(.25,.65*expected),.08],
                              np.r_[seedlocal+1.2,min(4.8,1.35*expected),1.0]),
                      max_nfev=45,ftol=1e-7,xtol=1e-7,gtol=1e-7)
    residual,photo=solve(fit.x);xy=coarse+fit.x[:2]
    rms=float(np.sqrt(np.mean(residual**2)));bound=bool(np.any(fit.active_mask))
    good=bool(fit.success and np.isfinite(xy).all() and photo[0]>0 and rms<.12
              and np.linalg.norm(xy-seed)<2 and not np.any(fit.active_mask[:2]))
    return dict(xy=xy if good else np.full(2,np.nan),valid=good,bound=bound,rms=rms,
                radius=float(fit.x[2]),edge=float(fit.x[3]))


def observe(image,seeds,n):
    corr=ncc_map(image)
    old=refine_indexed_circles(image,seeds,correlation=corr)
    xy=np.full((3,len(seeds),2),np.nan);valid=np.zeros((3,len(seeds)),bool)
    bounds=np.zeros_like(valid);rmse=np.full_like(valid,np.nan,dtype=float)
    xy[0]=old['xy'];valid[0]=old['valid']
    for i,seed in enumerate(seeds):
        if np.isfinite(old['coarse_xy'][i]).all():
            peak,ok=subpixel_ncc_peak(corr,old['coarse_xy'][i])
            if ok:
                c=continuous_circle(image,peak,iterations=1)
                if c['valid'] and np.linalg.norm(c['xy']-seed)<2:
                    xy[1,i]=c['xy'];valid[1,i]=True
        p=pupil_fit(image,seed,n)
        xy[2,i]=p['xy'];valid[2,i]=p['valid'];bounds[2,i]=p['bound'];rmse[2,i]=p['rms']
    return dict(xy=xy,valid=valid,bounds=bounds,rms=rmse,coarse_xy=old['coarse_xy'])


def mapping(ideal,out):
    new=np.load('runs/mars65_20261015_apertures/analysis/centers_F4_xy.npy')
    rc=sample_rc(ideal.shape,31,41)
    coeff=fit_indexed_affine(rc,ideal[rc[:,0],rc[:,1],::-1],np.ones(len(rc),bool))
    basis=coeff[1:].T
    continuous=(new-coeff[0])@np.linalg.inv(basis).T
    integer=np.rint(continuous).astype(int)
    nr,nc=np.indices(new.shape[:2]);shift=integer-np.stack([nc,nr],-1)
    assert np.all(shift==shift[0,0])
    assert (integer>=0).all() and integer[...,0].max()<ideal.shape[1] and integer[...,1].max()<ideal.shape[0]
    old=ideal[integer[...,1],integer[...,0],::-1]
    delta=np.linalg.norm(new-old,axis=-1)
    assert delta.max()<2
    dump(out/'identity_mapping.json',dict(new_grid_shape=new.shape,old_grid_shape=ideal.shape,
         new_col_row_to_old_col_row_offset=shift[0,0],matched_cells=int(delta.size),
         coordinate_order_new='XY0',coordinate_order_saved_ideal='YX0',
         current_F4_vs_saved_ideal_distance_px=q(delta),
         meaning='Explicit integer correspondence over every overlapping cell; does not prove mechanical stability or identical focus.'))
    return rc


def white(root):
    out=root/'white';out.mkdir(parents=True,exist_ok=True)
    assets=raw_asset_paths(load_config('configs.dataset_20251222'));ideal=np.load(assets['mla_centers_ideal'])
    rc=mapping(ideal,out);repeat_rc=sample_rc(ideal.shape,11,15)
    seeds=ideal[rc[:,0],rc[:,1],::-1].astype(float)
    repeat_seeds=ideal[repeat_rc[:,0],repeat_rc[:,1],::-1].astype(float)
    for n in STOPS:
        label=f'F{n:g}';folder=out/label;folder.mkdir(exist_ok=True)
        files=sorted((RAW/label).glob('*.raw'))
        assert len(files)==10 and all(p.stat().st_size==9344*7000 for p in files)
        start=time.perf_counter();mean=np.zeros((7000,9344),np.float32)
        reps=[]
        for i,path in enumerate(files):
            raw=np.fromfile(path,np.uint8).reshape(7000,9344)
            mean+=raw.astype(np.float32)/10
            cache=folder/f'repeat_{i:02d}.npz'
            if cache.exists():
                with np.load(cache,allow_pickle=False) as src:
                    assert str(src['filename'])==path.name and np.array_equal(src['cell_rc'],repeat_rc)
                    obs={k:src[k].copy() for k in ['xy','valid','bounds','rms','coarse_xy']}
            else:
                obs=observe(raw,repeat_seeds,n)
                np.savez_compressed(cache,**obs,filename=np.array(path.name),cell_rc=repeat_rc,methods=np.array(METHODS))
            reps.append(obs)
            print(label,'repeat',i+1,'valid',obs['valid'].sum(1).tolist(),'seconds',round(time.perf_counter()-start,1),flush=True)
        cache=folder/'mean_observations.npz'
        if cache.exists():
            with np.load(cache,allow_pickle=False) as src:
                assert np.array_equal(src['cell_rc'],rc)
                obs={k:src[k].copy() for k in ['xy','valid','bounds','rms','coarse_xy']}
        else:
            obs=observe(mean,seeds,n)
            np.savez_compressed(cache,**obs,cell_rc=rc,seeds_xy=seeds,methods=np.array(METHODS))
        summary=[]
        stack=np.stack([r['xy'] for r in reps]);flags=np.stack([r['valid'] for r in reps])
        for m,method in enumerate(METHODS):
            complete=flags[:,m].all(0)
            centered=stack[:,m,complete]-np.mean(stack[:,m,complete],axis=0)
            within=np.linalg.norm(centered,axis=-1)
            good=obs['valid'][m]
            coeff=None
            held=np.full((len(rc),2),np.nan)
            if good.sum()>=20:
                coeff=fit_indexed_affine(rc,obs['xy'][m],good)
                np.save(folder/f'{method}_affine_yx0.npy',affine_grid_yx0(coeff,ideal.shape))
                for fold in range(5):
                    test=(rc[:,0]+2*rc[:,1])%5==fold
                    if (good&~test).sum()<6:continue
                    c=fit_indexed_affine(rc,obs['xy'][m],good&~test)
                    held[test]=np.c_[np.ones(test.sum()),rc[test,1],rc[test,0]]@c
            summary.append(dict(method=method,requested_mean_cells=len(rc),valid_mean_cells=int(good.sum()),
                                repeat_all10_valid_cells=int(complete.sum()),requested_repeat_cells=len(repeat_rc),
                                repeat_centered_norm_px=q(within),repeat_vector_rms_px=float(np.sqrt(np.mean(within**2))) if complete.any() else None,
                                spatial_heldout_affine_residual_norm_px=q(np.linalg.norm(held[good]-obs['xy'][m,good],axis=1)),
                                mean_fit_bounds=int(obs['bounds'][m].sum()),coeff=coeff,
                                grid_fit_status='fitted' if coeff is not None else 'insufficient_valid_cells'))
        dump(folder/'summary.json',dict(f_number=n,methods=summary,source_files=[p.name for p in files],seconds=time.perf_counter()-start))
        print(label,'mean complete',obs['valid'].sum(1).tolist(),flush=True)
        del mean,raw;gc.collect()


def register(root):
    out=root/'white';assets=raw_asset_paths(load_config('configs.dataset_20251222'));ideal=np.load(assets['mla_centers_ideal'])
    a={}
    for label in ['F2.8','F4','F5.6']:
        with np.load(out/label/'mean_observations.npz') as src:a[label]={k:src[k].copy() for k in src.files}
    rc=a['F4']['cell_rc'];assert all(np.array_equal(d['cell_rc'],rc) for d in a.values())
    observations=[a['F2.8']['xy'][0],a['F4']['xy'][0],a['F4']['xy'][2],a['F5.6']['xy'][2]]
    common=a['F2.8']['valid'][0]&a['F4']['valid'][0]&a['F4']['valid'][2]&a['F5.6']['valid'][2]
    assert common.sum()>.5*len(rc)
    candidates=[dict(name=NAMES[0],grid_yx0_path=str(assets['mla_centers_ideal']),role='baseline',nan_fill='reject')]
    summary=[];grids={}
    for name,xy in zip(NAMES[1:5],observations):
        coeff=fit_indexed_affine(rc,xy,common);grid=affine_grid_yx0(coeff,ideal.shape)
        path=out/(name+'.npy');np.save(path,grid);grids[name]=grid
        candidates.append(dict(name=name,grid_yx0_path=str(path.resolve()),role='candidate',nan_fill='reject'))
        summary.append(dict(name=name,shared_white_cells=int(common.sum()),grid_delta_from_current_px=q(np.linalg.norm(grid.astype(float)-ideal,axis=-1))))
    affine=grids['F4_pupil_affine'];sample=affine[rc[:,0],rc[:,1],::-1]
    mat,_,_,inside=basis_matrix(sample,(7000,9344));assert inside.all()
    residual=observations[2]-sample
    theta,stats=fit_local(mat,residual,common)
    local=predict_grid(affine,theta,(7000,9344),1.)
    path=out/(NAMES[5]+'.npy');np.save(path,local)
    candidates.append(dict(name=NAMES[5],grid_yx0_path=str(path.resolve()),role='candidate',nan_fill='reject'))
    local_held=np.full_like(sample,np.nan)
    for fold in range(5):
        test=(rc[:,0]+2*rc[:,1])%5==fold
        c=fit_indexed_affine(rc,observations[2],common&~test)
        baseline=np.c_[np.ones(len(rc)),rc[:,1],rc[:,0]]@c
        bm,_,_,_=basis_matrix(baseline,(7000,9344))
        t,_=fit_local(bm,observations[2]-baseline,common&~test)
        local_held[test]=(baseline+bm@t.T)[test]
    summary.append(dict(name=NAMES[5],shared_white_cells=int(common.sum()),grid_delta_from_current_px=q(np.linalg.norm(local.astype(float)-ideal,axis=-1)),
                        spatial_heldout_residual_norm_px=q(np.linalg.norm(local_held[common]-observations[2][common],axis=1))))
    for c in candidates:
        g=np.load(c['grid_yx0_path']);assert g.shape==ideal.shape and np.isfinite(g).all()
        delta=np.linalg.norm(g.astype(float)-ideal,axis=-1);assert delta.max()<2
    dump(root/'candidate_manifest.json',dict(schema='E40_lattice_candidates_v1',experiment='five_aperture_center_study',coordinate_order='YX',coordinate_base=0,
         datasets=[dict(dataset='20251222',white_source='20261015_1',baseline='ideal_current',candidates=candidates)],
         scene_scores_used=False,candidate_selection='white_only_before_scene_evaluation'))
    dump(out/'candidate_summary.json',dict(candidates=summary,shared_white_cells=int(common.sum()),requested_white_cells=len(rc),
         selection='Six candidates predeclared in protocol. No scene data used. New-to-old transfer is tested, not assumed.'))
    print('registered',int(common.sum()),len(candidates),flush=True)


def synthetic(root):
    out=root/'synthetic';out.mkdir(exist_ok=True)
    rows=[];size=41;ss=8
    yy,xx=np.mgrid[:size*ss,:size*ss]
    xx=(xx+.5)/ss-.5;yy=(yy+.5)/ss-.5
    for n in STOPS:
        radius=25.2/(2*n)
        for scenario in ['uniform','gradient','clipped']:
            for py in np.linspace(-.4,.4,5):
                for px in np.linspace(-.4,.4,5):
                    truth=np.array([size//2+px,size//2+py])
                    value=np.zeros_like(xx);own=None;aperture=None
                    for jy in [-1,0,1]:
                        for ix in [-1,0,1]:
                            dx=xx-truth[0]-ix*9.01;dy=yy-truth[1]-jy*9.01
                            mask=(dx*dx+dy*dy)<radius**2
                            if scenario=='clipped':mask&=((dx-.7*radius)**2+dy*dy<(1.2*radius)**2)
                            illum=np.ones_like(dx)
                            if scenario!='uniform':illum=1+.25*dx/radius-.15*dy/radius
                            spot=mask*illum;value+=spot
                            if ix==jy==0:own=spot;aperture=mask
                    image=6+190*gaussian_filter(value,.3*ss,mode='constant').reshape(size,ss,size,ss).mean((1,3))
                    image=np.rint(image).astype(np.float32)
                    obs=observe(image,(truth+[.2,-.16])[None],n)
                    visible=np.array([(xx*aperture).sum()/aperture.sum(),(yy*aperture).sum()/aperture.sum()])
                    for m,name in enumerate(METHODS):
                        ok=bool(obs['valid'][m,0]);estimate=obs['xy'][m,0]
                        rows.append(dict(f_number=n,scenario=scenario,phase_x=px,phase_y=py,method=name,valid=ok,
                                         parent_center_error_px=float(np.linalg.norm(estimate-truth)) if ok else None,
                                         visible_aperture_center_error_px=float(np.linalg.norm(estimate-visible)) if ok else None,
                                         fit_bound=bool(obs['bounds'][m,0])))
    csvwrite(out/'per_case.csv',rows)
    summary=[]
    for n in STOPS:
        for scenario in ['uniform','gradient','clipped']:
            for name in METHODS:
                selected=[r for r in rows if r['f_number']==n and r['scenario']==scenario and r['method']==name]
                summary.append(dict(f_number=n,scenario=scenario,method=name,requested=len(selected),valid=sum(r['valid'] for r in selected),
                                    parent_error_px=q([r['parent_center_error_px'] for r in selected if r['valid']]),
                                    visible_aperture_error_px=q([r['visible_aperture_center_error_px'] for r in selected if r['valid']])))
    dump(out/'summary.json',dict(results=summary,independent_generator='8x8 pixel-area integration of hard pupils and neighbors; Gaussian optical blur; 8-bit quantization. Fitter uses 4x4 soft pupil and illumination plane.',
         warning='Known synthetic parent centers do not certify physical centers of real images. Clipped and parent centers differ.'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--phase',choices=['white','register','synthetic'],required=True);args=p.parse_args()
    cv2.setNumThreads(4);threadpool_limits(limits=1)
    if args.phase=='white':white(args.root)
    elif args.phase=='register':register(args.root)
    else:synthetic(args.root)


if __name__=='__main__':main()
