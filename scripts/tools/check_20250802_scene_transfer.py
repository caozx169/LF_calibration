"""Check candidate calibration bindings on natural LF/SL image pairs.

File-only MPDAT decoding in isolated workers. Matches and epipolar filtering
depend only on image intensities, not any candidate K/T. No T is fitted here.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile


def uint8_image(image):
    lo,hi=np.percentile(image[np.isfinite(image)],[.5,99.5])
    return np.rint(np.clip((np.nan_to_num(image)-lo)/max(hi-lo,1e-6),0,1)*255).astype(np.uint8)


def worker(job, output, models):
    from algorithms.preprocess.no_scan_preprocess import process_mpdat
    cv2.setNumThreads(4)
    cv2.setRNGSeed(0)
    gray,z,x,y=process_mpdat(job['mpdat'])
    raw=cv2.imread(job['bmp'],cv2.IMREAD_GRAYSCALE)
    area=cv2.resize(raw,(1035,775),interpolation=cv2.INTER_AREA).astype(np.float32)
    parity=None
    if job['LF_stack']:
        source=tifffile.imread(job['LF_stack'],key=4).astype(np.float32)
        reference=cv2.GaussianBlur(source,(0,0),2)
        variants={'none':area,'y':area[::-1],'x':area[:,::-1],'xy':area[::-1,::-1]}
        scores={label:float(np.corrcoef(cv2.GaussianBlur(np.ascontiguousarray(im),(0,0),2)[::4,::4].ravel(),reference[::4,::4].ravel())[0,1]) for label,im in variants.items()}
        parity=max(scores,key=scores.get)
        if scores[parity]<.95:
            raise ValueError(f"Processed/source image correspondence failed: {scores}")
        # Canonical LF uses raw y+x flip; compose source parity to reach it.
        lf=source
        if 'y' not in parity:lf=lf[::-1]
        if 'x' not in parity:lf=lf[:,::-1]
        mode='retained_center_view_with_source_verified_parity'
    else:
        scores=None
        lf=area[::-1,::-1]
        mode='raw_area_approximation_no_calibrated_center_stack_available'
    lf8=uint8_image(np.ascontiguousarray(lf));sl8=np.rint(np.clip(gray,0,255)).astype(np.uint8)
    sift=cv2.SIFT_create(nfeatures=5000)
    ks,ds=sift.detectAndCompute(sl8,None);kl,dl=sift.detectAndCompute(lf8,None)
    if ds is None or dl is None:raise ValueError('No SIFT descriptors')
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    forward=matcher.knnMatch(ds,dl,k=2);reverse=matcher.match(dl,ds)
    back={m.queryIdx:m.trainIdx for m in reverse}
    matches=[m for m,n in forward if m.distance<.72*n.distance and back.get(m.trainIdx)==m.queryIdx]
    if len(matches)<12:raise ValueError(f'Only {len(matches)} mutual descriptor matches')
    slxy=np.float64([ks[m.queryIdx].pt for m in matches]);lfxy=np.float64([kl[m.trainIdx].pt for m in matches])
    F,mask=cv2.findFundamentalMat(slxy,lfxy,cv2.USAC_MAGSAC,1.5,.999,10000)
    if F is None or mask is None:raise ValueError('Intensity-only fundamental filtering failed')
    keep=mask.ravel().astype(bool);slxy,lfxy=slxy[keep],lfxy[keep]
    valid=np.isfinite(x)&np.isfinite(y)&np.isfinite(z)&(z>0)&~((x==0)&(y==0)&(z==1500))
    support=[]
    for px,py in slxy:
        ix,iy=int(np.floor(px)),int(np.floor(py))
        support.append(0<=ix<x.shape[1]-1 and 0<=iy<x.shape[0]-1 and valid[iy:iy+2,ix:ix+2].all())
    support=np.array(support);slxy,lfxy=slxy[support],lfxy[support]
    if len(slxy)<8:raise ValueError(f'Only {len(slxy)} feature matches with valid XYZ')
    mapx=slxy[:,0].astype(np.float32)[None];mapy=slxy[:,1].astype(np.float32)[None]
    xyz=np.stack([cv2.remap(a,mapx,mapy,cv2.INTER_LINEAR).ravel() for a in (x,y,z)],axis=1)*[1,-1,1]
    candidates=[];projections={}
    for model in models:
        K,D,T=np.array(model['K']),np.array(model['D']),np.array(model['T']);R,t=T[:3,:3],T[:3,3]
        uv=cv2.projectPoints(xyz,cv2.Rodrigues(R)[0],t,K,D)[0].reshape(-1,2)
        errors=np.linalg.norm(uv-lfxy,axis=1)
        projections[model['group']]=uv
        candidates.append(dict(calibration_group=model['group'],median_px=float(np.median(errors)),
                               p75_px=float(np.percentile(errors,75)),below_3px=int((errors<3).sum()),
                               below_8px=int((errors<8).sum()),matches=len(errors)))
    candidates.sort(key=lambda q:q['median_px']);best=candidates[0]
    stem=f"{job['group']}__Pic_{job['pic_index']}"
    np.savez_compressed(output/(stem+'_matches.npz'),sl_pixel_xy=slxy,LF_canonical_xy=lfxy,SL_xyz_Yflipped_mm=xyz)
    image=cv2.cvtColor(lf8,cv2.COLOR_GRAY2BGR);projected=projections[best['calibration_group']]
    for observed,predicted in zip(lfxy,projected):
        if np.linalg.norm(predicted-observed)>15:continue
        o,p=tuple(np.rint(observed).astype(int)),tuple(np.rint(predicted).astype(int))
        cv2.circle(image,o,3,(0,220,0),1);cv2.circle(image,p,2,(0,0,255),-1);cv2.line(image,o,p,(0,210,255),1)
    cv2.putText(image,f"{job['group']} Pic_{job['pic_index']}: {best['calibration_group']} {best['median_px']:.2f}px ({len(xyz)} matches)",(12,26),cv2.FONT_HERSHEY_SIMPLEX,.52,(0,0,255),1,cv2.LINE_AA)
    cv2.imwrite(str(output/(stem+'_best_projection.jpg')),image)
    result=dict(**job,LF_coordinate_input=mode,source_parity=parity,source_parity_correlations=scores,
                mutual_descriptor_matches=len(matches),epipolar_inliers=int(keep.sum()),valid_XYZ_matches=len(xyz),
                candidates=candidates,best_calibration=best['calibration_group'],
                boundary='Sparse SIFT feature localization/occlusion/SDK XYZ can affect errors; raw-area LF input is approximate. This ranks existing K/T; no alignment or K/T refit.')
    (output/(stem+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mapping',type=Path,default=Path('runs/calibration/20261113_20250802_capture_mapping'))
    parser.add_argument('--calibration',type=Path,default=Path('docs/calibration/evidence/20261113_20250802_group_calibration/comparison.json'))
    parser.add_argument('--worker',type=int)
    args=parser.parse_args();output=args.mapping/'scene_transfer';output.mkdir(parents=True,exist_ok=True)
    models=json.loads(args.calibration.read_text(encoding='utf-8'))['groups']
    if args.worker is not None:
        jobs=json.loads((output/'jobs.json').read_text(encoding='utf-8'));r=worker(jobs[args.worker],output,models)
        print(json.dumps(dict(group=r['group'],pic=r['pic_index'],best=r['best_calibration'],scores=[(x['calibration_group'],round(x['median_px'],2)) for x in r['candidates']],matches=r['valid_XYZ_matches'])),flush=True)
        return
    with (args.mapping/'raw_frame_inventory.csv').open(encoding='utf-8-sig',newline='') as f:frames=list(csv.DictReader(f))
    groups=sorted({r['group'] for r in frames if not r['group'].startswith('checkboard')})
    jobs=[]
    for group in groups:
        own=sorted([r for r in frames if r['group']==group],key=lambda r:int(r['pic_index']))
        available=[(i,r) for i,r in enumerate(own) if r['mpdat'] and int(r['mpdat_count_in_directory'])==1]
        chosen=sorted({0,len(available)//2,len(available)-1})
        path=Path('D:/BBNC/Dataset/20250802/lf')/group/'chosenviews'
        stacks=sorted([p for p in path.glob('*.tif') if p.stem.isdigit()],key=lambda p:int(p.stem))
        if stacks and len(stacks)!=len(own):raise ValueError(f'Processed/raw counts differ for {group}')
        for idx in chosen:
            position,r=available[idx]
            jobs.append(dict(group=group,pic_index=int(r['pic_index']),sample_directory=r['sample_directory'],bmp=r['bmp'],mpdat=r['mpdat'],LF_stack=str(stacks[position]) if stacks else None))
    (output/'jobs.json').write_text(json.dumps(jobs,ensure_ascii=False,indent=2),encoding='utf-8')
    progress=[]
    for i,job in enumerate(jobs):
        path=output/f"{job['group']}__Pic_{job['pic_index']}.json"
        if not path.is_file():
            p=subprocess.run([sys.executable,'-m','scripts.tools.check_20250802_scene_transfer','--mapping',str(args.mapping),'--calibration',str(args.calibration),'--worker',str(i)],capture_output=True,text=True,errors='replace')
            if p.returncode:
                progress.append(dict(**job,status='FAILED',error=p.stderr[-1800:]))
                print(json.dumps(dict(group=job['group'],pic=job['pic_index'],status='FAILED',error=p.stderr[-400:])),flush=True)
                continue
        row=json.loads(path.read_text(encoding='utf-8'));progress.append(row)
        print(json.dumps(dict(group=row['group'],pic=row['pic_index'],best=row['best_calibration'],scores=[(x['calibration_group'],round(x['median_px'],2)) for x in row['candidates']],matches=row['valid_XYZ_matches'])),flush=True)
    (output/'summary.json').write_text(json.dumps(progress,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(status='COMPLETE',jobs=len(jobs),failed=sum(x.get('status')=='FAILED' for x in progress))),flush=True)


if __name__=='__main__':main()
