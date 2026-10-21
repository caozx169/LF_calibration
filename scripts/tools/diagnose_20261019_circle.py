"""Read-only RAW/stack probes of 20261019 disparity-systematic-error causes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

from analyze_20261019_circle_disparity import build_sampling_maps, read_mono8, VIEW_OFFSETS
from circle_target_subpixel import locate_disk, measure_disk

UV=np.asarray(VIEW_OFFSETS,float)[:,::-1]


def reduce_disparity(xy):
    xy=np.asarray(xy,float)
    return float(-np.sum((xy-xy[4])*UV)/np.sum(UV**2))


def remap(raw,mx,my,interpolation):
    return np.stack([cv2.remap(raw.astype(np.float32,copy=False),x,y,interpolation,
                              borderMode=cv2.BORDER_REPLICATE) for x,y in zip(mx,my)])


def cross_center(view, circle):
    """Midpoints of opposite straight edges, away from junction and arm tips."""
    cx,cy,r=circle
    along=np.r_[np.arange(-.55*r,-.22*r,.5),np.arange(.22*r,.55*r,.5)]
    across=np.arange(-.30*r,.30*r,.125)
    centers=[]
    for axis in range(2):
        aa,bb=np.meshgrid(across,along)
        xx,yy=(cx+aa,cy+bb) if axis==0 else (cx+bb,cy+aa)
        profile=map_coordinates(view.astype(float),[yy,xx],order=1)
        grad=np.gradient(gaussian_filter1d(profile,.6/.125,axis=1),.125,axis=1)
        edges=[]
        for sign,mask in [(-1,across<0),(1,across>0)]:
            columns=np.flatnonzero(mask)
            idx=columns[np.argmax(sign*grad[:,mask],axis=1)]
            idx=np.clip(idx,1,len(across)-2);rows=np.arange(len(along))
            g=sign*grad
            left,peak,right=g[rows,idx-1],g[rows,idx],g[rows,idx+1]
            denom=left-2*peak+right
            sub=np.divide(.5*(left-right),denom,out=np.zeros_like(denom),where=abs(denom)>1e-10)
            edges.append(across[idx]+np.clip(sub,-.75,.75)*.125)
        centers.append(float((cx if axis==0 else cy)+np.mean((edges[0]+edges[1])/2)))
    return centers


def observers(views, seed):
    fits=[measure_disk(v,seed) for v in views]
    xy=np.array([[r['cx'],r['cy']] for r in fits])
    ell=np.array([cv2.fitEllipse(r['edge_xy'].astype(np.float32))[0] for r in fits])
    result=dict(circle_D=reduce_disparity(xy),ellipse_D=reduce_disparity(ell),
                circle_xy=xy.tolist(),ellipse_xy=ell.tolist(),
                radius=[r['radius'] for r in fits],edge_rms=[r['edge_rms'] for r in fits],
                circle_valid=[bool(r['valid']) for r in fits])
    cross=np.array([cross_center(v,[f['cx'],f['cy'],f['radius']]) for v,f in zip(views,fits)])
    result['cross_edges_D']=reduce_disparity(cross);result['cross_edges_xy']=cross.tolist()
    cx,cy,r=fits[4]['cx'],fits[4]['cy'],fits[4]['radius']
    # sqrt(2)*.55 < 1: every pixel is strictly inside the disk; no ring edges.
    half=int(.55*r)
    x0,y0=int(cx)-half,int(cy)-half
    patches=views[:,y0:y0+2*half+1,x0:x0+2*half+1]
    lo,hi=np.percentile(patches[4],[5,95])
    normal=np.clip((patches-lo)/max(hi-lo,1e-6),0,1).astype(np.float32)
    u8=np.rint(normal*255).astype(np.uint8)
    points=cv2.goodFeaturesToTrack(u8[4],maxCorners=20,qualityLevel=.03,minDistance=8,blockSize=7)
    if points is None:
        raise ValueError('No cross texture feature found')
    lk=np.full((9,len(points),2),np.nan)
    fb=np.full((9,len(points)),np.nan)
    lk[4]=points[:,0];fb[4]=0
    for v in range(9):
        if v==4:continue
        side,st,_=cv2.calcOpticalFlowPyrLK(u8[4],u8[v],points,None,winSize=(21,21),maxLevel=2,
                                         criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,60,1e-4))
        back,st2,_=cv2.calcOpticalFlowPyrLK(u8[v],u8[4],side,None,winSize=(21,21),maxLevel=2,
                                          criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,60,1e-4))
        error=np.linalg.norm(back[:,0]-points[:,0],axis=1)
        valid=(st[:,0]>0)&(st2[:,0]>0)&(error<.1)
        lk[v,valid]=side[valid,0];fb[v]=error
    good=np.isfinite(lk).all(axis=(0,2))
    result['LK_common_points']=int(good.sum())
    if good.sum():
        result['LK_cross_D']=reduce_disparity(np.median(lk[:,good]-lk[4,good],axis=1))
        result['LK_point_D']=[reduce_disparity(lk[:,i]) for i in np.flatnonzero(good)]
    ecc=np.zeros((9,2));scores=[]
    for v in range(9):
        if v==4:scores.append(1.);continue
        cc,warp=cv2.findTransformECC(normal[4],normal[v],np.eye(2,3,dtype=np.float32),
              cv2.MOTION_TRANSLATION,(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,100,1e-7),None,3)
        ecc[v]=warp[:,2];scores.append(float(cc))
    result['ECC_cross_D']=reduce_disparity(ecc);result['ECC_correlation']=scores
    result['inner_crop_max']=[float(x.max()) for x in patches]
    result['inner_crop_fraction_ge254']=[float(np.mean(x>=254)) for x in patches]
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--points',nargs='+',type=int)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(2)
    record=json.loads((args.base/'source_manifest.json').read_text(encoding='utf-8'))
    grid=np.load(args.base/'mla_centers_ideal.npy');mx,my,*_=build_sampling_maps(grid)
    white=np.load(args.base.parent/'white_mean.npy')
    white_views={k:remap(white,mx,my,v) for k,v in [('linear',cv2.INTER_LINEAR),('cubic',cv2.INTER_CUBIC),('lanczos',cv2.INTER_LANCZOS4),('nearest',cv2.INTER_NEAREST)]}
    results=[]
    for entry in record['frames']:
        point=entry['point']
        if entry['repeat']!=1 or (args.points and point not in args.points):continue
        raw=read_mono8(Path(entry['source'])).astype(np.float32)
        linear=remap(raw,mx,my,cv2.INTER_LINEAR);seed=locate_disk(linear[4])
        variants={'linear':linear}
        for method,inter in [('cubic',cv2.INTER_CUBIC),('lanczos',cv2.INTER_LANCZOS4),('nearest',cv2.INTER_NEAREST)]:
            variants[method]=remap(raw,mx,my,inter)
        variants['linear_white_before']=remap(raw/np.maximum(white,10)*150,mx,my,cv2.INTER_LINEAR)
        for name in ['linear','cubic','lanczos','nearest']:
            variants[name+'_white_after']=variants[name]/np.maximum(white_views[name],10)*150
        row=dict(point=point,Z_m=record['distances_m'][point-1],source=entry['source'],variants={})
        for name,stack in variants.items():
            try:row['variants'][name]=observers(stack,seed)
            except Exception as e:row['variants'][name]={'error':type(e).__name__+': '+str(e)}
        results.append(row)
        (args.out/'current_probe.json').write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf-8')
        print(point,{k:round(v.get('circle_D',float('nan')),5) for k,v in row['variants'].items()},flush=True)


if __name__=='__main__':main()
