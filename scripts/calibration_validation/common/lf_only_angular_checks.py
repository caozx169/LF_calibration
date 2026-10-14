"""E31: reference-free historical LF geometry and PSF diagnostics.

169-page layout is bound to realign/imwriteTFmeta source and paired chosenviews.
64-page legacy files retain an unresolved layout; only page-to-page tracking is
reported there. No source image/parameter is modified; no depth sensor is used.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import scipy.io as sio
from scipy.stats import spearmanr
import tifffile

REPO=Path(__file__).resolve().parents[3]
OUT=RUNS_ROOT / 'calibration/20261009_lf_only_angular_checks'
NATIVE=Path("D:/BBNC/Dataset")
UV=np.array([[-2,0],[-1,0],[0,-2],[0,-1],[0,0],[0,1],[0,2],[1,0],[2,0]],float)
PAGE169=((UV[:,0]+6)*13+UV[:,1]+6).astype(int)
SETS=[("20250505","focus1"),("20250505","focus2"),
      ("20250702","center"),("20250702","random"),
      ("20251021","center"),("20251021","checkboard"),("20251021","mtf"),
      ("20251021","random"),("20251021","real"),
      ("20251024","circle"),("20251024","mtf"),("20251029","circle")]


def q(a):
    a=np.asarray(a);a=a[np.isfinite(a)]
    if not a.size:return dict(n=0,p05=None,median=None,p95=None)
    return dict(n=int(a.size),**dict(zip(["p05","median","p95"],map(float,np.percentile(a,[5,50,95])))))


def write_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})


def numeric_sort(p):
    try:return (0,float(p.stem))
    except ValueError:return (1,p.stem)


def select_paths(paths,all_frames=False):
    paths=sorted(paths,key=numeric_sort)
    if all_frames or len(paths)<=3:return paths
    return [paths[i] for i in sorted(set([0,len(paths)//2,len(paths)-1]))]


def read_pages(path,pages):
    with tifffile.TiffFile(path) as t:
        header=dict(pages=len(t.pages),native_shape_hw=list(t.pages[0].shape),dtype=str(t.pages[0].dtype),
                    description=t.pages[0].description)
        images=np.stack([t.pages[int(i)].asarray() for i in pages]).astype(np.float32)
    return images,header


def chosen_mapping_check(raw,chosen_path,pages=None):
    if not chosen_path.exists():return dict(status="chosen_stack_missing",path=str(chosen_path))
    with tifffile.TiffFile(chosen_path) as t:
        if len(t.pages)!=9:return dict(status="unexpected_chosen_page_count",pages=len(t.pages))
        chosen=np.stack([t.pages[i].asarray()[::8,::8] for i in range(9)]).astype(float)
    source=raw[:,::8,::8].astype(float)
    if chosen.shape!=source.shape:return dict(status="shape_mismatch",source_shape=list(source.shape),chosen_shape=list(chosen.shape))
    good=np.isfinite(source)&np.isfinite(chosen)&(source>0)&(chosen>.02)&(chosen<.95)
    ratios=source[good]/chosen[good]
    if not ratios.size:return dict(status="no_unsaturated_positive_mapping_samples")
    scale=float(np.median(ratios))
    predicted=np.clip(source/scale,0,1)
    err=abs(predicted-chosen)
    finite=np.isfinite(err)
    mae=float(np.mean(err[finite]));p95=float(np.percentile(err[finite],95))
    informative=finite&((source/scale>.02)|(chosen>.02))
    per_info=[float(np.percentile(err[i][informative[i]],95)) if informative[i].any() else None for i in range(9)]
    min_info=min(int(x.sum()) for x in informative)
    matched=min_info>=25 and all(x is not None and x<2e-5 for x in per_info)
    return dict(status="matched_by_shared_scale_clip" if matched else "source_layout_supported_photometric_pair_not_exact",
                path=str(chosen_path),source_pages_zero_based=list(map(int,pages if pages is not None else PAGE169)),recovered_shared_scale=scale,
                comparison_samples=int(finite.sum()),mae_normalized=mae,p95_normalized=p95,
                per_view_informative_p95=per_info,minimum_informative_samples_per_view=min_info,
                p95_informative_max=max(x for x in per_info if x is not None) if any(x is not None for x in per_info) else None,
                per_view_mae=[float(np.mean(err[i][finite[i]])) for i in range(9)],
                boundary="Shared-scale/clip agreement at informative per-view P95 binds these paired selected pages; "
                         "a nonexact comparison does not by itself disprove layout if White processing differs.")


def normalize_tracking_images(images,center,maxdim=1100,shared_percentiles=None):
    lo,hi=np.percentile(images[np.isfinite(images)],[.5,99.5]) if shared_percentiles is None else shared_percentiles
    scale=min(1.,maxdim/max(images.shape[1:]))
    raw=[];norm=[]
    center_lo,center_hi=np.percentile(images[center][np.isfinite(images[center])],[.5,99.5])
    for im in images:
        x=np.nan_to_num(im,nan=lo,posinf=hi,neginf=lo)
        rawim=np.clip((x-lo)/max(hi-lo,1e-7),0,1)
        il,ih=np.percentile(x,[.5,99.5])
        adjusted=(x-il)/max(ih-il,1e-7)*(center_hi-center_lo)+center_lo
        normim=np.clip((adjusted-lo)/max(hi-lo,1e-7),0,1)
        shape=(round(im.shape[1]*scale),round(im.shape[0]*scale))
        raw.append(cv2.resize(np.rint(rawim*255).astype(np.uint8),shape,interpolation=cv2.INTER_AREA))
        norm.append(cv2.resize(np.rint(normim*255).astype(np.uint8),shape,interpolation=cv2.INTER_AREA))
    return np.stack(raw),np.stack(norm),scale,dict(shared_percentiles=[float(lo),float(hi)],analysis_scale=scale,
        normalization="raw uses one shared percentile range; normalized applies per-view 0.5/99.5 affine normalization to center range",
        boundary="Stored processed stacks, not sensor RAW; image-level normalization is a controlled proxy, not calibrated irradiance.")


def track(im,points,center,scale):
    n=len(points);nv=len(im)
    xy=np.full((nv,n,2),np.nan,np.float32)
    fb=np.full((nv,n),np.nan,float)
    valid=np.zeros((nv,n),bool)
    photometric=np.full((nv,n),np.nan,float)
    xy[center]=points;fb[center]=0;valid[center]=True;photometric[center]=0
    params=dict(winSize=(25,25),maxLevel=4,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,.005))
    source=im[center]
    for i in range(nv):
        if i==center:continue
        target,status,_=cv2.calcOpticalFlowPyrLK(source,im[i],points.reshape(-1,1,2),None,**params)
        returned,back_status,_=cv2.calcOpticalFlowPyrLK(im[i],source,target,None,**params)
        target=target.reshape(-1,2);returned=returned.reshape(-1,2)
        err=np.linalg.norm(returned-points,axis=1)/scale
        ok=(status.ravel()>0)&(back_status.ravel()>0)&np.isfinite(err)
        ok&=(target[:,0]>2)&(target[:,0]<im.shape[2]-3)&(target[:,1]>2)&(target[:,1]<im.shape[1]-3)
        # Fixed native-pixel threshold across families, before common masking.
        ok&=err<=1.0
        xy[i]=target;fb[i]=err;valid[i]=ok
        a=cv2.remap(source.astype(np.float32)/255,points[:,0].reshape(-1,1),points[:,1].reshape(-1,1),cv2.INTER_LINEAR).ravel()
        b=cv2.remap(im[i].astype(np.float32)/255,target[:,0].reshape(-1,1),target[:,1].reshape(-1,1),cv2.INTER_LINEAR).ravel()
        photometric[i]=abs(a-b)
    return xy/scale,fb,valid,photometric


def epi_models(xy,uv):
    """Linear angular plane vs separable quadratic; leave target views out."""
    A=np.column_stack([np.ones(len(uv)),uv])
    B=np.column_stack([A,uv[:,0]**2,uv[:,1]**2])
    flat=xy.reshape(len(uv),-1)
    p1=A@np.linalg.lstsq(A,flat,rcond=None)[0]
    p2=B@np.linalg.lstsq(B,flat,rcond=None)[0]
    e1=np.linalg.norm((p1-flat).reshape(xy.shape),axis=-1)
    e2=np.linalg.norm((p2-flat).reshape(xy.shape),axis=-1)
    test1=[];test2=[]
    for i in range(len(uv)):
        if np.all(uv[i]==0):continue
        keep=np.arange(len(uv))!=i
        b1=np.linalg.lstsq(A[keep],flat[keep],rcond=None)[0]
        b2=np.linalg.lstsq(B[keep],flat[keep],rcond=None)[0]
        test1.extend(np.linalg.norm((A[i]@b1-flat[i]).reshape(-1,2),axis=1))
        test2.extend(np.linalg.norm((B[i]@b2-flat[i]).reshape(-1,2),axis=1))
    return dict(linear_fit_error_native_px=q(e1),quadratic_fit_error_native_px=q(e2),
                linear_leave_view_out_native_px=q(test1),quadratic_leave_view_out_native_px=q(test2),
                linear_fit_rms_native_px=float(np.sqrt(np.mean(e1**2))),
                quadratic_fit_rms_native_px=float(np.sqrt(np.mean(e2**2))),
                linear_leave_view_out_mean_native_px=float(np.mean(test1)),
                quadratic_leave_view_out_mean_native_px=float(np.mean(test2)),
                quadratic_leave_view_out_better_fraction=float(np.mean(np.asarray(test2)<test1)))


def frame_check(ds,setname,path,pages,uv,out,chosen=None,fixed_points_native=None,shared_percentiles=None):
    key=ds+"__"+setname+"__"+path.stem
    dest=out/"frames"/(key+".json")
    if dest.exists():return json.loads(dest.read_text(encoding="utf-8"))
    started=time.monotonic()
    images,header=read_pages(path,pages)
    center=int(np.flatnonzero(np.all(uv==0,axis=1))[0]) if uv is not None else 0
    raw,norm,scale,prep=normalize_tracking_images(images,center,shared_percentiles=shared_percentiles)
    pts=(np.asarray(fixed_points_native,dtype=np.float32)*scale).reshape(-1,1,2) if fixed_points_native is not None else cv2.goodFeaturesToTrack(raw[center],maxCorners=300,qualityLevel=.02,minDistance=12,blockSize=5)
    rec=dict(dataset=ds,set=setname,source=str(path),key=key,header=header,
             pages_zero_based=list(map(int,pages)),reference_local_page=center,
             reference_native_page=int(pages[center]),angular_uv_vu=uv.tolist() if uv is not None else None,
             mapping_status=("source_plus_chosen_pixels" if chosen is not None else "source_verified_by_narrow_chosen_pairs") if uv is not None else "unknown_64_page_layout_page0_reference_only",
             preprocessing=prep,field_variant="not_available_with_validated_layout_and_session_mapping")
    rec['seed_policy']='frozen narrow-cross center feature IDs and shared intensity percentiles' if fixed_points_native is not None else 'center-image GFTT'
    if chosen is not None:rec["chosen_mapping_check"]=chosen_mapping_check(images,chosen)
    if pts is None:
        rec["status"]="no_features";write_json(dest,rec);return rec
    pts=pts.reshape(-1,2)
    tracks={k:track(a,pts,center,scale) for k,a in [("raw",raw),("exposure_normalized",norm)]}
    common=np.logical_and.reduce([v[2].all(axis=0) for v in tracks.values()])
    rec.update(status="computed",initial_features=len(pts),common_all_views_both_modes=int(common.sum()),modes={})
    common_observations=np.logical_and.reduce([v[2] for v in tracks.values()])
    for mode,(xy,fb,valid,photo) in tracks.items():
        noncenter=np.arange(len(images))!=center
        m=dict(valid_observations=int(valid[noncenter].sum()),possible_observations=int(noncenter.sum()*len(pts)),
               all_view_features=int(valid.all(axis=0).sum()),
               valid_features_per_local_page=valid.sum(axis=1).tolist(),
               forward_backward_native_px=q(fb[noncenter][valid[noncenter]]),
               paired_observation_forward_backward_native_px=q(fb[noncenter][common_observations[noncenter]]),
               common_forward_backward_native_px=q(fb[noncenter][:,common]),
               common_tracked_sample_intensity_abs_diff=q(photo[noncenter][:,common]))
        if uv is not None and common.sum()>=8:m["epi"]=epi_models(xy[:,common],uv)
        else:m["epi_status"]="layout_unresolved" if uv is None else "insufficient_common_tracks"
        rec["modes"][mode]=m
    np.savez_compressed(out/"tracks"/(key+".npz"),points_native=pts/scale,common=common,
        raw_xy=tracks["raw"][0],raw_fb=tracks["raw"][1],raw_valid=tracks["raw"][2],
        normalized_xy=tracks["exposure_normalized"][0],normalized_fb=tracks["exposure_normalized"][1],normalized_valid=tracks["exposure_normalized"][2])
    rec["seconds"]=time.monotonic()-started
    write_json(dest,rec)
    print(key+": "+str(rec["common_all_views_both_modes"])+" common features",flush=True)
    return rec


def enrich_cached_frames(frames,out):
    for rec in frames:
        if rec.get("status")!="computed":continue
        trackpath=out/"tracks"/(rec["key"]+".npz")
        if trackpath.exists():
            with np.load(trackpath) as t:
                points=t['points_native']
                rec['feature_seed_bbox_native_xy']=[np.min(points,axis=0).tolist(),np.max(points,axis=0).tolist()]
                common=t["raw_valid"]&t["normalized_valid"]
                noncenter=np.arange(common.shape[0])!=rec["reference_local_page"]
                for mode,prefix in [("raw","raw"),("exposure_normalized","normalized")]:
                    rec["modes"][mode]["valid_features_per_local_page"]=t[prefix+"_valid"].sum(axis=1).tolist()
                    rec["modes"][mode]["paired_observation_forward_backward_native_px"]=q(t[prefix+"_fb"][noncenter][common[noncenter]])
        if rec["dataset"]!="20240511":
            h,w=rec["header"]["native_shape_hw"]
            factor=h/537 if abs(h/537-w/717)<1e-6 else None
            rec["units"]=dict(angular_step="one stored [v,u] index increment, not scan motion or radians",
                native_space="one retained output image pixel",spatial_grid_factor_vs_537x717=factor,
                factor_boundary="Dimension ratio is an output sampling factor; physical scan motion not independently checked.")
            if factor:
                for mode in rec["modes"].values():
                    if "epi" in mode:
                        mode["epi"]["linear_leave_view_out_mean_in_537_grid_pixels"]=mode["epi"]["linear_leave_view_out_mean_native_px"]/factor
                        mode["epi"]["quadratic_leave_view_out_mean_in_537_grid_pixels"]=mode["epi"]["quadratic_leave_view_out_mean_native_px"]/factor
            mapping=rec.get("chosen_mapping_check",{})
            if mapping.get('path') and 'per_view_informative_p95' not in mapping:
                multiplier=rec.get('historical_chosen_angular_multiplier',1) or 1
                mapped_pages=((UV[:,0]*multiplier+6)*13+UV[:,1]*multiplier+6).astype(int)
                imgs,_=read_pages(Path(rec['source']),mapped_pages)
                mapping=chosen_mapping_check(imgs,Path(mapping['path']),pages=mapped_pages)
                rec['chosen_mapping_check']=mapping
            if mapping.get("status")=="matched_by_shared_scale_clip":
                rec["historical_chosen_angular_multiplier"]=rec.get('historical_chosen_angular_multiplier',1)
            elif mapping.get("status")=="source_layout_supported_photometric_pair_not_exact":
                pages2=((UV[:,0]*2+6)*13+UV[:,1]*2+6).astype(int)
                imgs,_=read_pages(Path(rec["source"]),pages2)
                second=chosen_mapping_check(imgs,Path(mapping["path"]),pages=pages2)
                rec["chosen_mapping_original_step1"]=mapping
                rec["chosen_mapping_step2_check"]=second
                if second.get("status")=="matched_by_shared_scale_clip":
                    rec["chosen_mapping_check"]=second
                    rec["historical_chosen_angular_multiplier"]=2
                else:rec["historical_chosen_angular_multiplier"]=None
        else:rec["units"]=dict(native_space="one retained output image pixel",angular_step=None)
        write_json(out/"frames"/(rec["key"]+".json"),rec)
    return frames


def wide_checks(out):
    root=out/"wide_fixed_seed"
    for p in [root,root/"frames",root/"tracks"]:p.mkdir(parents=True,exist_ok=True)
    wide_uv=np.array([[v,0] for v in range(-6,7)]+[[0,u] for u in range(-6,7) if u!=0],float)
    pages=((wide_uv[:,0]+6)*13+wide_uv[:,1]+6).astype(int)
    rows=[]
    for ds,setname in SETS:
        paths=sorted((NATIVE/ds/"raw/lf"/setname).glob("*.tif"),key=numeric_sort)
        if not paths:continue
        key=ds+'__'+setname+'__'+paths[0].stem
        narrow=json.loads((out/'frames'/(key+'.json')).read_text(encoding='utf-8'))
        with np.load(out/'tracks'/(key+'.npz')) as t:
            fixed=t['points_native'].copy();narrow_common=t['common'].copy()
        rec=frame_check(ds,setname,paths[0],pages,wide_uv,root,fixed_points_native=fixed,
                        shared_percentiles=narrow['preprocessing']['shared_percentiles'])
        with np.load(root/'tracks'/(key+'.npz')) as t:
            rec['same_seed_narrow_common']=int(narrow_common.sum())
            rec['same_seed_wide_common']=int(t['common'].sum())
            rec['wide_common_outside_narrow_common']=int(np.sum(t['common']&~narrow_common))
            rec['seed_native_max_difference']=float(np.max(abs(t['points_native']-fixed)))
        rows.append(rec)
    rows=enrich_cached_frames(rows,root)
    write_json(out/"wide_summary.json",dict(date="2026-10-09",frames=rows,source_pages=pages.tolist(),uv_vu=wide_uv.tolist(),
        scope="first retained stack per 169-page set, full central row/column 25 views; same sources, center feature IDs and gray-level percentiles as narrow experiment",
        boundary="Additional angular profile on 12 already counted source files, not additional independent scenes. "
                 "Wider-angle common-mask loss is paired by feature ID; geometric error values still have different mask populations unless explicitly intersected."))
    write_csv(out/"wide_frame_metrics.csv",rows)
    draw_wide(rows,wide_uv,out)
    return rows


def draw_wide(rows,uv,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(18,5),layout='constrained')
    x=np.arange(len(rows))
    axs[0].bar(x-.18,[r['same_seed_narrow_common'] for r in rows],.36,label='inner +/-1/2 cross')
    axs[0].bar(x+.18,[r['same_seed_wide_common'] for r in rows],.36,label='full +/-6 cross')
    axs[0].set_xticks(x,[r['dataset']+'/'+r['set'] for r in rows],rotation=70,ha='right',fontsize=7)
    axs[0].set_ylabel('same center feature IDs, both photometric variants')
    axs[0].set_title('Paired angular coverage: same center seeds and gray scale')
    axs[0].legend(fontsize=8)
    selected=next(r for r in rows if r['dataset']=='20251021' and r['set']=='checkboard')
    for mode in ['raw','exposure_normalized']:
        axs[1].plot(uv[:13,0],selected['modes'][mode]['valid_features_per_local_page'][:13],'o-',label=mode)
    axs[1].set_xlabel('stored vertical angular index offset')
    axs[1].set_ylabel('tracks passing 1 native px FB closure')
    axs[1].set_title('1021 checkerboard, first frame: central column profile')
    axs[1].legend(fontsize=8)
    selected=[r for r in rows if 'epi' in r['modes']['exposure_normalized']]
    xx=np.arange(len(selected))
    axs[2].bar(xx-.18,[r['modes']['exposure_normalized']['epi']['linear_leave_view_out_mean_native_px'] for r in selected],.36,label='linear')
    axs[2].bar(xx+.18,[r['modes']['exposure_normalized']['epi']['quadratic_leave_view_out_mean_native_px'] for r in selected],.36,label='quadratic')
    axs[2].set_xticks(xx,[r['dataset']+'/'+r['set'] for r in selected],rotation=70,ha='right',fontsize=7)
    axs[2].set_ylabel('leave-view-out error (native output px)')
    axs[2].set_title('Wide profile only; surviving population, no GT accuracy claim')
    axs[2].legend(fontsize=8)
    fig.suptitle('E31: full central cross on 12 already-counted source frames; diagonal angles remain untested')
    fig.savefig(out/'wide_angular_profile.png',dpi=155);plt.close(fig)


def psf_metrics(patch):
    p=np.asarray(patch,float)
    border=np.r_[p[0],p[-1],p[:,0],p[:,-1]]
    bg=float(np.nanmedian(border))
    mass=np.maximum(np.nan_to_num(p)-bg,0)
    energy=mass.sum()
    if energy<=0:return dict(valid=False)
    h,w=p.shape;yy,xx=np.mgrid[:h,:w]
    cx=float((xx*mass).sum()/energy);cy=float((yy*mass).sum()/energy)
    dx=xx-cx;dy=yy-cy
    cov=np.array([[(mass*dx*dx).sum(),(mass*dx*dy).sum()],[(mass*dx*dy).sum(),(mass*dy*dy).sum()]])/energy
    eig=np.linalg.eigvalsh(cov)
    radius=np.hypot(dx,dy).ravel();order=np.argsort(radius)
    cumulative=np.cumsum(mass.ravel()[order])/energy
    r50=float(radius[order[min(int(np.searchsorted(cumulative,.5)),len(order)-1)]])
    r80=float(radius[order[min(int(np.searchsorted(cumulative,.8)),len(order)-1)]])
    perimeter=np.zeros_like(mass,bool);perimeter[:2]=True;perimeter[-2:]=True;perimeter[:,:2]=True;perimeter[:,-2:]=True
    return dict(valid=True,background=bg,positive_energy=float(energy),centroid_xy=[cx,cy],
                r50_patch_px=r50,r80_patch_px=r80,rms_radius_patch_px=float(np.sqrt(eig.sum())),
                covariance_axis_ratio=float(np.sqrt(eig[1]/eig[0])) if eig[0]>1e-9 else None,
                effective_area_pixels=float(energy**2/np.square(mass).sum()),
                peak_energy_fraction=float(mass.max()/energy),half_peak_pixel_count=int(np.sum(mass>=.5*mass.max())),
                outer_two_pixel_energy_fraction=float(mass[perimeter].sum()/energy))


def legacy_virtual_camera_kd(out):
    """Calibrate one explicitly fixed saved page, without claiming its angle."""
    paths=sorted((NATIVE/'20240511/LF/calibration').glob('*/*_scan.tif'))
    pattern=(26,17)  # first saved target visibly labels 18x27 squares
    obs=[];detections=[];image_size=None
    for path in paths:
        a=tifffile.imread(path,key=0)
        h,w=a.shape;scale=min(1.,1600/max(h,w))
        lo,hi=np.percentile(a,[.5,99.5])
        im=np.rint(np.clip((a.astype(float)-lo)/max(hi-lo,1e-6),0,1)*255).astype(np.uint8)
        im=cv2.resize(im,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
        ok,c=cv2.findChessboardCornersSB(im,pattern,flags=cv2.CALIB_CB_NORMALIZE_IMAGE|cv2.CALIB_CB_EXHAUSTIVE|cv2.CALIB_CB_ACCURACY)
        row=dict(source=str(path),page_zero_based=0,pattern_inner_xy=list(pattern),detected=bool(ok),
                 detector_shape_hw=list(im.shape),native_shape_hw=[h,w])
        if ok:
            c=c.reshape(-1,2).astype(np.float32)
            c[:,0]/=im.shape[1]/w;c[:,1]/=im.shape[0]/h
            row['corners']=len(c);obs.append((path,c));image_size=(w,h)
        detections.append(row)
        print('legacy page0 K/D detector '+path.parent.name+': '+str(ok),flush=True)
    rec=dict(dataset='20240511',virtual_camera='fixed saved page0 of original *_scan.tif; angular coordinate unresolved; not center',
        pattern_inner_xy=list(pattern),saved_source_frames=len(paths),detected_frames=len(obs),detections=detections,
        physical_square_size='not used for K/D; unit grid only, no metric depth claim')
    if len(obs)<8:
        rec['status']='insufficient_full_pattern_poses';write_json(out/'legacy_virtual_camera_kd_summary.json',rec);return rec
    obj=np.zeros((np.prod(pattern),3),np.float32);obj[:,:2]=np.mgrid[:pattern[0],:pattern[1]].T.reshape(-1,2)
    options=dict(none=cv2.CALIB_ZERO_TANGENT_DIST|cv2.CALIB_FIX_K1|cv2.CALIB_FIX_K2|cv2.CALIB_FIX_K3,
                 radial2=cv2.CALIB_ZERO_TANGENT_DIST|cv2.CALIB_FIX_K3)
    rows=[];models=[]
    for name,flag in options.items():
        for fold in range(5):
            train=[i for i in range(len(obs)) if i%5!=fold];test=[i for i in range(len(obs)) if i%5==fold]
            rms,K,D,rv,tv=cv2.calibrateCamera([obj for i in train],[obs[i][1].reshape(-1,1,2) for i in train],image_size,None,None,
                flags=flag,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,100,1e-9))
            models.append(dict(model=name,fold=fold,train_keys=[str(obs[i][0]) for i in train],test_keys=[str(obs[i][0]) for i in test],
                train_rms_native_px=float(rms),K=K.tolist(),D=D.ravel().tolist()))
            for i in test:
                ok,rvec,tvec=cv2.solvePnP(obj,obs[i][1],K,D,flags=cv2.SOLVEPNP_ITERATIVE)
                if not ok:rows.append(dict(model=name,fold=fold,source=str(obs[i][0]),status='pose_failed'));continue
                projected=cv2.projectPoints(obj,rvec,tvec,K,D)[0].reshape(-1,2)
                err=np.linalg.norm(projected-obs[i][1],axis=1)
                rows.append(dict(model=name,fold=fold,source=str(obs[i][0]),status='computed',points=len(err),
                    heldout_K_test_pose_rms_native_px=float(np.sqrt(np.mean(err**2))),mean_native_px=float(np.mean(err))))
    rec.update(status='computed',folds=5,image_size_wh=list(image_size),models=models,per_frame=rows,
        by_model={name:dict(heldout_K_pose_rms_native_px=q([r['heldout_K_test_pose_rms_native_px'] for r in rows if r['model']==name and r['status']=='computed']),
            fx_across_folds=q([m['K'][0][0] for m in models if m['model']==name]),
            cx_across_folds=q([m['K'][0][2] for m in models if m['model']==name]),
            cy_across_folds=q([m['K'][1][2] for m in models if m['model']==name])) for name in options},
        boundary='Test poses use test-image corners, while K/D are train-fold only. This is conditional image reprojection, '
                 'not independent point depth. Scan reconstruction, target print/flatness and virtual-camera identity remain in the chain.')
    write_json(out/'legacy_virtual_camera_kd_summary.json',rec);write_csv(out/'legacy_virtual_camera_kd_per_frame.csv',rows)
    return rec


def psf_checks(out):
    rows=[];summaries=[]
    for branch in ["psf","aberration"]:
        path=NATIVE/"20250317"/branch/"data.mat"
        if not path.exists():continue
        d=sio.loadmat(path);psfs=np.asarray(d["psfs"]);centers=np.asarray(d["centers"])
        extent=np.ptp(centers,axis=0);mid=(centers.min(axis=0)+centers.max(axis=0))/2
        field_radius=np.linalg.norm((centers-mid)/np.maximum(extent/2,1e-6),axis=1)
        source_rows=[]
        for pos in range(psfs.shape[2]):
            for group in range(psfs.shape[3]):
                m=psf_metrics(psfs[:,:,pos,group])
                source_rows.append(dict(dataset="20250317",branch=branch,position=pos,group=group,
                    source=str(path),stored_center_components=centers[pos].tolist(),bbox_normalized_position_radius=float(field_radius[pos]),**m))
        rows.extend(source_rows)
        good=[r for r in source_rows if r["valid"]]
        summary=dict(dataset="20250317",branch=branch,source=str(path),patch_shape=list(psfs.shape[:2]),
            positions=psfs.shape[2],groups=psfs.shape[3],samples=len(source_rows),valid=len(good),
            r50_patch_px=q([r["r50_patch_px"] for r in good]),r80_patch_px=q([r["r80_patch_px"] for r in good]),
            outer_two_pixel_energy_fraction=q([r["outer_two_pixel_energy_fraction"] for r in good]),
            half_peak_pixel_count=q([r["half_peak_pixel_count"] for r in good]),
            covariance_axis_ratio=q([r["covariance_axis_ratio"] for r in good if r["covariance_axis_ratio"] is not None]),
            field_radius_vs_r80_spearman=float(spearmanr([r["bbox_normalized_position_radius"] for r in good],[r["r80_patch_px"] for r in good]).statistic),
            per_group=[dict(group=g,r80_patch_px=q([r["r80_patch_px"] for r in good if r["group"]==g])) for g in range(psfs.shape[3])],
            units="PSF array pixel units; stored center coordinates retained without physical pitch or Zernike interpretation",
            boundary="13 groups are not assumed to be 13 angular views. Field radius is normalized stored-coordinate bbox, "
                     "not calibrated sensor FOV/optical axis. Cache branches are not ranked as optical correction success.")
        position_rows=[]
        for pos in range(psfs.shape[2]):
            r=[r for r in good if r["position"]==pos]
            position_rows.append(dict(position=pos,stored_center_components=centers[pos].tolist(),
                r80_median=float(np.median([x["r80_patch_px"] for x in r])),
                r80_group_std=float(np.std([x["r80_patch_px"] for x in r]))))
        target=np.array([r["r80_median"] for r in position_rows])
        normalized=(centers-mid)/np.maximum(extent/2,1e-6)
        x,y=normalized[:,0],normalized[:,1]
        designs=dict(constant=np.ones((len(x),1)),radial=np.column_stack([np.ones(len(x)),x*x+y*y]),
                     polynomial2d=np.column_stack([np.ones(len(x)),x,y,x*x,x*y,y*y]))
        predictions={name:np.zeros(len(x)) for name in designs}
        for fold in range(5):
            test=np.arange(len(x))%5==fold
            for name,design in designs.items():
                predictions[name][test]=design[test]@np.linalg.lstsq(design[~test],target[~test],rcond=None)[0]
        summary["position_radius80_summary"]=q(target)
        summary["position_holdout_radius80_mae_pixels"]={name:float(np.mean(abs(p-target))) for name,p in predictions.items()}
        summary["position_holdout_protocol"]="five interleaved position folds; all 13 groups of one field position stay together; target is median R80 over stored groups"
        summary["position_stats"]=position_rows
        for pos,r in enumerate(position_rows):
            r.update({"heldout_"+name:float(p[pos]) for name,p in predictions.items()})
        write_csv(out/("psf_0317_"+branch+"_position_metrics.csv"),position_rows)
        summaries.append(summary)
    root=NATIVE/"20260604/psf_remap"
    frames=sorted(p for p in root.glob("*.tif") if "_" not in p.stem)
    spots=[];frame_rows=[]
    for path in frames:
        a=tifffile.imread(path,key=40).astype(np.float32)
        local=cv2.dilate(a,np.ones((11,11),np.uint8))
        peaks=(a==local)&(a>=max(10,float(a.max())*.5))
        peaks[:8]=False;peaks[-8:]=False;peaks[:,:8]=False;peaks[:,-8:]=False
        yy,xx=np.where(peaks);order=np.argsort(a[yy,xx])[::-1]
        accepted=[]
        for ix in order:
            x,y=int(xx[ix]),int(yy[ix])
            if any((x-px)**2+(y-py)**2<100 for px,py in accepted):continue
            patch=a[y-6:y+7,x-6:x+7]
            m=psf_metrics(patch)
            if not m["valid"] or m["half_peak_pixel_count"]>16:continue
            accepted.append((x,y))
            spots.append(dict(dataset="20260604",branch="saved_center_view_bright_compact_candidates",source=str(path),
                              center_page_zero_based=40,peak_xy=[x,y],peak_dn=float(a[y,x]),**m))
            if len(accepted)==5:break
        frame_rows.append(dict(source=str(path),candidates=len(accepted),center_view_max=float(a.max())))
    good=[r for r in spots if r["valid"]]
    summaries.append(dict(dataset="20260604",frames=len(frames),frames_with_compact_candidate=sum(r["candidates"]>0 for r in frame_rows),
        candidate_spots=len(good),r50_patch_px=q([r["r50_patch_px"] for r in good]),r80_patch_px=q([r["r80_patch_px"] for r in good]),
        half_peak_pixel_count=q([r["half_peak_pixel_count"] for r in good]),
        half_peak_le2_fraction=float(np.mean([r["half_peak_pixel_count"]<=2 for r in good])) if good else None,
        peak_dn=q([r["peak_dn"] for r in good]),
        frame_rows=frame_rows,units="prefield output pixels / uint8 DN; no physical pixel pitch inferred",
        boundary="Bright compact candidates are source-QC, not certified optical point sources. "
                 "Reflections/noise and quantization may contribute. One/two-pixel spots cannot support precise continuous aberration inference."))
    rows.extend(spots)
    write_csv(out/"psf_per_sample.csv",rows);write_json(out/"psf_summary.json",summaries)
    return summaries


def draw(frames,psfs,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups={}
    for r in frames:
        if r.get("status")=="computed":groups.setdefault((r["dataset"],r["set"]),[]).append(r)
    labels=[a+"/"+b for a,b in groups]
    fig,axs=plt.subplots(1,3,figsize=(18,5),layout="constrained")
    for j,mode in enumerate(["raw","exposure_normalized"]):
        offset=(j-.5)*.36;x=np.arange(len(groups))+offset
        vals=[];quad=[];coverage=[]
        for rs in groups.values():
            er=[r["modes"][mode]["epi"] for r in rs if "epi" in r["modes"][mode]]
            vals.append(np.median([e["linear_leave_view_out_mean_native_px"] for e in er]) if er else np.nan)
            quad.append(np.median([e["quadratic_leave_view_out_mean_native_px"] for e in er]) if er else np.nan)
            coverage.append(np.mean([r['modes'][mode]['all_view_features']/r['initial_features'] for r in rs]))
        axs[0].bar(x,coverage,.36,label=mode)
        axs[1].bar(x,vals,.36,label=mode)
        axs[2].bar(x,quad,.36,label=mode)
    axs[0].set_title("Same initial center seeds; per-variant coverage")
    axs[0].set_ylabel("feature fraction passing every tested page")
    axs[1].set_title("Linear angular plane: leave target view out")
    axs[2].set_title("Quadratic: leave target view out")
    for ax in axs[1:]:ax.set_ylabel("native output px; scan factors differ")
    for ax in axs:
        ax.set_xticks(np.arange(len(groups)),labels,rotation=70,ha="right",fontsize=7)
        ax.legend(fontsize=8)
    fig.suptitle("E31: reference-free consistency only; 20240511 layout unresolved, no EPI fit there")
    fig.savefig(out/"angular_checks.png",dpi=155);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(16,4.5),layout="constrained")
    for p in psfs:
        if p["dataset"]=="20250317":
            axs[0].plot([x["group"] for x in p["per_group"]],[x["r80_patch_px"]["median"] for x in p["per_group"]],"o-",label=p["branch"])
    axs[0].set_title("0317: cached 45x45 PSF crops")
    axs[0].set_xlabel("stored group index; angular meaning unresolved")
    axs[0].set_ylabel("median 80% energy radius (crop px)")
    axs[0].legend()
    p=next(x for x in psfs if x["dataset"]=="20250317" and x['branch']=='psf')
    position=np.asarray([r['stored_center_components'] for r in p['position_stats']])
    scatter=axs[1].scatter(position[:,0],position[:,1],c=[r['r80_median'] for r in p['position_stats']],s=22,cmap='viridis')
    axs[1].set_xlabel('stored coordinate component 0')
    axs[1].set_ylabel('stored coordinate component 1')
    axs[1].set_title('0317: per-position median R80, groups kept together')
    fig.colorbar(scatter,ax=axs[1],label='R80 (crop px)')
    p=next(x for x in psfs if x["dataset"]=="20260604")
    axs[2].bar([0,1],[p["half_peak_le2_fraction"],1-p["half_peak_le2_fraction"]])
    axs[2].set_xticks([0,1],["1-2 px at half peak",">2 px at half peak"])
    axs[2].set_ylabel("fraction of detected compact candidates")
    axs[2].set_title("0604: sampling limits, no aberration fit")
    fig.savefig(out/"psf_sampling.png",dpi=160);plt.close(fig)


def validate_outputs(out):
    """Audit saved scientific outputs and independent analytic trajectory anchors."""
    summary=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    wide=json.loads((out/'wide_summary.json').read_text(encoding='utf-8'))
    kd=json.loads((out/'legacy_virtual_camera_kd_summary.json').read_text(encoding='utf-8'))
    psf=json.loads((out/'psf_summary.json').read_text(encoding='utf-8'))
    checks={}
    def check(name,passed,**evidence):
        checks[name]=dict(passed=bool(passed),**evidence)
    frames=summary['frames']
    check('primary_roster',len(frames)==55 and summary['counts']['computed']==55 and summary['counts']['errors']==0,
          **summary['counts'])
    check('source_page_literal',PAGE169.tolist()==[58,71,82,83,84,85,86,97,110],pages=PAGE169.tolist())
    mapped=[r for r in frames if 'chosen_mapping_check' in r]
    max_info=max(r['chosen_mapping_check']['p95_informative_max'] for r in mapped)
    min_info=min(r['chosen_mapping_check']['minimum_informative_samples_per_view'] for r in mapped)
    mapping_ok=all(r['chosen_mapping_check']['status']=='matched_by_shared_scale_clip' and
        r['chosen_mapping_check']['source_pages_zero_based']==
        (((UV*r['historical_chosen_angular_multiplier'])[:,0]+6)*13+
         (UV*r['historical_chosen_angular_multiplier'])[:,1]+6).astype(int).tolist() for r in mapped)
    multipliers={str(m):sum(r['historical_chosen_angular_multiplier']==m for r in mapped) for m in [1,2]}
    check('informative_chosen_mapping',len(mapped)==41 and mapping_ok and max_info<2e-5 and min_info>=25
          and multipliers=={'1':29,'2':12},pairs=len(mapped),maximum_per_view_informative_p95=max_info,
          minimum_informative_pixels_per_view=min_info,multiplier_counts=multipliers)
    wf=wide['frames']
    check('wide_same_seeds_subset',len(wf)==12 and all(r['seed_native_max_difference']==0 and
          r['wide_common_outside_narrow_common']==0 and r['same_seed_wide_common']<=r['same_seed_narrow_common'] for r in wf),
          profiles=len(wf),maximum_seed_difference=max(r['seed_native_max_difference'] for r in wf),
          outside_narrow_common=sum(r['wide_common_outside_narrow_common'] for r in wf))
    by_key={r['key']:r for r in frames}
    check('wide_same_gray_scale',all(r['preprocessing']['shared_percentiles']==
          by_key[r['key']]['preprocessing']['shared_percentiles'] for r in wf))
    base=np.array([[100.,200.],[310.,140.]])
    bv=np.array([[2.,.3],[-1.,.5]])
    bu=np.array([[.2,1.3],[.4,-1.5]])
    linear=base[None]+UV[:,0,None,None]*bv+UV[:,1,None,None]*bu
    quadratic=linear+UV[:,0,None,None]**2*np.array([[.1,-.2],[.3,.1]])+UV[:,1,None,None]**2*np.array([[.2,.3],[-.1,.2]])
    sl=epi_models(linear,UV);sq=epi_models(quadratic,UV)
    check('analytic_linear_trajectory',sl['linear_leave_view_out_mean_native_px']<1e-10,
          linear_leave_view_out=sl['linear_leave_view_out_mean_native_px'])
    check('analytic_quadratic_trajectory',sq['quadratic_leave_view_out_mean_native_px']<1e-10 and
          sq['linear_leave_view_out_mean_native_px']>.01,
          linear_leave_view_out=sq['linear_leave_view_out_mean_native_px'],
          quadratic_leave_view_out=sq['quadratic_leave_view_out_mean_native_px'])
    legacy=[r for r in frames if r['dataset']=='20240511']
    legacy_norm=[r['modes']['exposure_normalized']['all_view_features'] for r in legacy]
    raw_obs=sum(r['modes']['raw']['valid_observations'] for r in legacy)
    norm_obs=sum(r['modes']['exposure_normalized']['valid_observations'] for r in legacy)
    possible=sum(r['modes']['raw']['possible_observations'] for r in legacy)
    check('legacy_coverage_and_unresolved_layout',len(legacy)==14 and all(r['initial_features']==300 and
          r['angular_uv_vu'] is None and r['reference_native_page']==0 and
          r['modes']['raw']['all_view_features']==0 and r['common_all_views_both_modes']==0 and
          'epi' not in r['modes']['raw'] for r in legacy) and min(legacy_norm)==250 and max(legacy_norm)==284 and
          (raw_obs,norm_obs,possible)==(8881,28270,29400),
          frames=len(legacy),normalized_all_view_range=[min(legacy_norm),max(legacy_norm)],
          raw_valid_observations=raw_obs,normalized_valid_observations=norm_obs,possible_observations=possible)
    models=kd['models']
    kd_ok=len(models)==10 and kd['detected_frames']==14 and all(r['corners']==442 for r in kd['detections'])
    for model in ['none','radial2']:
        current=[r for r in models if r['model']==model]
        heldout=[key for r in current for key in r['test_keys']]
        kd_ok &= len(current)==5 and len(heldout)==len(set(heldout))==14
    kd_ok &= all(not set(r['train_keys'])&set(r['test_keys']) and
                 np.isfinite(np.asarray(r['K'])).all() and np.isfinite(r['D']).all() for r in models)
    check('fixed_virtual_camera_kd_folds',kd_ok,detected_frames=kd['detected_frames'],models=len(models))
    patches=[r for r in psf if r['dataset']=='20250317']
    spots=next(r for r in psf if r['dataset']=='20260604')
    check('psf_sample_counts',len(patches)==2 and all(r['samples']==r['valid']==2431 and
          r['positions']==187 and r['groups']==13 for r in patches) and spots['frames']==23 and
          spots['frames_with_compact_candidate']==23 and spots['candidate_spots']==31 and
          abs(spots['half_peak_le2_fraction']-23/31)<1e-12,
          cache_patches=sum(r['samples'] for r in patches),spot_frames=spots['frames'],spot_candidates=spots['candidate_spots'])
    check('psf_position_predictions_finite',all(np.isfinite(list(r['position_holdout_radius80_mae_pixels'].values())).all()
          and len(r['position_stats'])==187 for r in patches))
    report=REPO/'docs/calibration/experiments/20261009_lf_only_angular_checks_e31.md'
    missing=[]
    for href in re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8')):
        if href.startswith(('http:','https:','#')):continue
        target=Path(href) if re.match(r'^[A-Za-z]:[/\\]',href) else report.parent/href
        if target.resolve()==(out/'validation.json').resolve():continue  # This invocation creates that artifact below.
        if not target.exists():missing.append(str(target))
    check('report_links',not missing,missing=missing)
    result=dict(date='2026-10-09',all_passed=all(r['passed'] for r in checks.values()),checks=checks)
    write_json(out/'validation.json',result)
    if not result['all_passed']:raise RuntimeError('Validation failed: '+str([k for k,v in checks.items() if not v['passed']]))
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--out",type=Path,default=OUT)
    ap.add_argument("--psf-only",action="store_true")
    ap.add_argument("--wide-only",action="store_true",help="25-view full central-row/column profile on first stack per set")
    ap.add_argument("--legacy-kd-only",action="store_true",help="Fixed saved page0 2D K/D; no central-view/metric-depth assumption")
    ap.add_argument("--validate-only",action="store_true",help="Audit saved results and analytic trajectory anchors without re-reading images")
    args=ap.parse_args()
    out=args.out
    for root in [out,out/"frames",out/"tracks"]:root.mkdir(parents=True,exist_ok=True)
    if args.validate_only:
        r=validate_outputs(out);print(json.dumps(dict(all_passed=r['all_passed'],checks=len(r['checks']))),flush=True);return
    if args.psf_only:
        p=psf_checks(out);print(json.dumps(p),flush=True);return
    if args.wide_only:
        rows=wide_checks(out);print(json.dumps(dict(wide_profiles=len(rows))),flush=True);return
    if args.legacy_kd_only:
        r=legacy_virtual_camera_kd(out);print(json.dumps(dict(status=r['status'],detected_frames=r['detected_frames'])),flush=True);return
    frames=[];inventory=[]
    for ds,setname in SETS:
        root=NATIVE/ds/"raw/lf"/setname
        paths=sorted(root.glob("*.tif"),key=numeric_sort)
        chosen=select_paths(paths,all_frames=(ds=="20251021" and setname=="checkboard"))
        inventory.append(dict(dataset=ds,set=setname,source_dir=str(root),available_stacks=len(paths),evaluated_stacks=len(chosen),
                              selection="all checkerboard frames" if len(paths)==len(chosen) else "first/middle/last numeric stems",
                              mapping_source="main_lidar.m:23-38; realign.m:12-14; imwriteTFmeta.m:9-15",
                              angular_grid=13,center_page_zero_based=84,source_selected_pages_zero_based=PAGE169.tolist(),
                              angular_step_unit="one stored Nnum=13 angular sampling increment, not a scan position"))
        for path in chosen:
            try:frames.append(frame_check(ds,setname,path,PAGE169,UV,out,chosen=NATIVE/ds/"lf"/setname/"chosenviews"/path.name))
            except Exception as exc:frames.append(dict(dataset=ds,set=setname,source=str(path),status="error",error=f"{type(exc).__name__}: {exc}"))
    legacy=sorted((NATIVE/"20240511/LF/calibration").glob("*/*_scan.tif"))
    legacy_pages=[0,9,18,27,36,45,54,63]
    inventory.append(dict(dataset="20240511",set="calibration",source_dir=str(NATIVE/"20240511/LF/calibration"),
        available_stacks=len(legacy),evaluated_stacks=len(legacy),selection="all retained original *_scan.tif",
        mapping_source="not located in searched legacy source roots; TIFF has no angular metadata",
        angular_grid=None,center_page_zero_based=None,
        boundary="64 pages do not prove an 8x8 angular layout. Reference page0 is arbitrary, not central. "
                 "Only direct page-to-page feature/FB consistency is evaluated; no angular EPI polynomial is fitted."))
    for path in legacy:
        try:frames.append(frame_check("20240511","calibration",path,legacy_pages,None,out))
        except Exception as exc:frames.append(dict(dataset="20240511",set="calibration",source=str(path),status="error",error=f"{type(exc).__name__}: {exc}"))
    frames=enrich_cached_frames(frames,out)
    for group in inventory:
        rs=[r for r in frames if r['dataset']==group['dataset'] and r['set']==group['set']]
        group['historical_chosen_angular_multipliers']=sorted({r['historical_chosen_angular_multiplier'] for r in rs if r.get('historical_chosen_angular_multiplier') is not None})
        group['pixel_matched_chosen_pairs']=sum(r.get('chosen_mapping_check',{}).get('status')=='matched_by_shared_scale_clip' for r in rs)
    psfs=psf_checks(out)
    summary=dict(date="2026-10-09",script=str(Path(__file__)),scope="stored stacks and cached PSF arrays; no SL/model/capture",
        source_inventory=inventory,frames=frames,psf=psfs,
        counts=dict(selected_frames=len(frames),computed=sum(r.get("status")=="computed" for r in frames),
                    errors=sum(r.get("status")=="error" for r in frames),source_sets=len(inventory)),
        limitations=["Feature/FB/EPI consistency is not absolute depth or correct correspondence truth.",
                     "Static/pupil/scan/resampling/texture mechanisms are not separated by these proxies.",
                     "Raw mode means the already processed retained full-view stack, not sensor RAW.",
                     "Sampling frequency and optical state differ; native-pixel errors are not cross-hardware accuracy rankings.",
                     "No historical field package was found with a validated mapping for these 13x13/64-page inputs."])
    write_json(out/"summary.json",summary);write_csv(out/"source_inventory.csv",inventory)
    write_csv(out/"frame_metrics.csv",frames);draw(frames,psfs,out)
    print(json.dumps(summary["counts"]),flush=True)


if __name__=="__main__":main()
