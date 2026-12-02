"""Diagnostic comparison on archived 13x13 cross9 stacks and projected LiDAR maps."""
from pathlib import Path
import json
import cv2
import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter1d,map_coordinates
from scipy.optimize import least_squares
from diagnose_20261019_circle import reduce_disparity
from audit_historical_lidar_circle import fit_metrics

OUT=Path('runs/20261019_circle_disparity/diagnosis')
ROOT=Path('D:/BBNC/Dataset/20251029/lf/circle/chosenviews')


def locate(view):
    img=np.clip(view*255,0,255).astype('uint8')
    c=cv2.HoughCircles(cv2.GaussianBlur(img,(5,5),1),cv2.HOUGH_GRADIENT,1,40,
                       param1=80,param2=55,minRadius=55,maxRadius=200)
    if c is None:raise ValueError('No Hough target')
    seed=c[0,0].astype(float)
    theta=np.linspace(0,2*np.pi,720,endpoint=False);rad=np.arange(.65*seed[2],1.1*seed[2],.25)
    xy=seed[:2]+np.stack([np.cos(theta),np.sin(theta)],1)[:,None]*rad[None,:,None]
    p=map_coordinates(view,[xy[...,1],xy[...,0]],order=1)
    grad=-np.gradient(gaussian_filter1d(p.mean(0),2))
    seed[2]=rad[np.argmax(grad)]
    return seed


def measure(view,seed):
    theta=np.linspace(0,2*np.pi,720,endpoint=False);unit=np.c_[np.cos(theta),np.sin(theta)]
    center=seed[:2].copy();radii=np.full(720,seed[2]);ellipse=None
    for iteration in range(3):
        band=22 if iteration==0 else 5
        delta=np.arange(-band,band+.01,.125)
        xy=center+unit[:,None]*(radii[:,None]+delta[None,:])[...,None]
        p=map_coordinates(view*255,[xy[...,1],xy[...,0]],order=1)
        grad=-np.gradient(gaussian_filter1d(p,.6/.125,axis=1),.125,axis=1)
        j=np.argmax(grad,axis=1);j=np.clip(j,1,len(delta)-2);i=np.arange(720)
        l,c,r=grad[i,j-1],grad[i,j],grad[i,j+1];den=l-2*c+r
        sub=np.divide(.5*(l-r),den,out=np.zeros_like(den),where=abs(den)>1e-10)
        edge=center+unit*(radii+delta[j]+np.clip(sub,-.75,.75)*.125)[:,None]
        contrast=np.mean(p[:,:8],1)-np.mean(p[:,-8:],1)
        good=(j>5)&(j<len(delta)-6)&(contrast>10)&(c>1)
        if good.sum()<500:raise ValueError(f'Edge coverage {good.sum()}/720')
        ellipse=cv2.fitEllipse(edge[good].astype('float32'))
        center=np.array(ellipse[0]);a,b=np.array(ellipse[1])/2;angle=np.deg2rad(ellipse[2])
        radii=1/np.sqrt((np.cos(theta-angle)/a)**2+(np.sin(theta-angle)/b)**2)
    fit=least_squares(lambda p: np.linalg.norm(edge[good]-p[:2],axis=1)-p[2],
                      [*center,np.mean(radii)],loss='soft_l1',f_scale=.25)
    v=edge[good]-center;ca,sa=np.cos(angle),np.sin(angle)
    norm=np.sqrt(((v[:,0]*ca+v[:,1]*sa)/a)**2+((-v[:,0]*sa+v[:,1]*ca)/b)**2)
    residual=(norm-1)*np.sqrt(a*b)
    if np.sqrt(np.mean(residual**2))>1:raise ValueError('Ellipse edge residual >1 px')
    return dict(circle_xy=fit.x[:2].tolist(),ellipse_xy=center.tolist(),ellipse=ellipse,
                radius=float(min(a,b)),coverage=float(good.mean()),ellipse_rms=float(np.sqrt(np.mean(residual**2))))


def texture(views,fit):
    cx,cy=fit['ellipse_xy'];half=int(.55*fit['radius']);x0,y0=int(cx)-half,int(cy)-half
    patches=views[:,y0:y0+2*half+1,x0:x0+2*half+1]
    lo,hi=np.percentile(patches[4],[5,95]);normal=np.clip((patches-lo)/max(hi-lo,1e-6),0,1).astype('float32')
    u8=np.rint(normal*255).astype('uint8')
    p=cv2.goodFeaturesToTrack(u8[4],maxCorners=20,qualityLevel=.03,minDistance=8,blockSize=7)
    shifts=np.zeros((9,len(p),2));valid=np.ones(len(p),bool);ecc=np.zeros((9,2));corr=[]
    for k in range(9):
        if k==4:continue
        q,st,_=cv2.calcOpticalFlowPyrLK(u8[4],u8[k],p,None,winSize=(21,21),maxLevel=2,
                                     criteria=(3,60,1e-4))
        back,st2,_=cv2.calcOpticalFlowPyrLK(u8[k],u8[4],q,None,winSize=(21,21),maxLevel=2,criteria=(3,60,1e-4))
        valid&=(st[:,0]>0)&(st2[:,0]>0)&(np.linalg.norm(back[:,0]-p[:,0],axis=1)<.1)
        shifts[k]=q[:,0]-p[:,0]
        cc,warp=cv2.findTransformECC(normal[4],normal[k],np.eye(2,3,dtype='float32'),cv2.MOTION_TRANSLATION,(3,100,1e-7),None,3)
        ecc[k]=warp[:,2];corr.append(float(cc))
    return dict(LK_n=int(valid.sum()),LK_D=reduce_disparity(np.median(shifts[:,valid],axis=1)) if valid.any() else None,
                ECC_D=reduce_disparity(ecc),ECC_min_correlation=min(corr))


def main():
    cv2.setNumThreads(2);rows=[];thumbs=[]
    for point in range(1,30):
        path=ROOT/f'{point:02d}.tif';views=tifffile.imread(path);row=dict(point=point,stack=str(path))
        thumb=cv2.cvtColor(np.clip(views[4]*255,0,255).astype('uint8'),cv2.COLOR_GRAY2BGR)
        try:
            seed=locate(views[4]);fits=[measure(v,seed) for v in views]
            row.update(circle_D=reduce_disparity([f['circle_xy'] for f in fits]),
                       ellipse_D=reduce_disparity([f['ellipse_xy'] for f in fits]),
                       fits=fits,**texture(views,fits[4]))
            depth=tifffile.imread(ROOT/f'{point:02d}_z.tif')
            yy,xx=np.indices(depth.shape);cx,cy=fits[4]['ellipse_xy'];radius=.6*fits[4]['radius']
            mask=(xx-cx)**2+(yy-cy)**2<radius**2;good=mask&np.isfinite(depth)&(depth>0)
            row['reference_coverage']=float(good.sum()/mask.sum())
            if row['reference_coverage']<.8:raise ValueError('Insufficient projected LiDAR coverage')
            row['Z_reference']=float(depth[good].mean());row['reference_std']=float(depth[good].std())
            cv2.ellipse(thumb,fits[4]['ellipse'],(0,255,0),1)
        except Exception as e:row['error']=type(e).__name__+': '+str(e)
        cv2.putText(thumb,str(point)+(' ERROR' if 'error' in row else ''),(10,30),0,1,(0,0,255),2)
        thumbs.append(cv2.resize(thumb,(358,268)));rows.append(row)
        (OUT/'historical_20251029_observers.json').write_text(json.dumps(rows,indent=2,allow_nan=False),encoding='utf-8')
        print(point,{k:row.get(k) for k in ['Z_reference','circle_D','ellipse_D','LK_D','ECC_D','error']},flush=True)
    thumbs.append(np.zeros_like(thumbs[0]))
    cv2.imwrite(str(OUT/'historical_20251029_detection_qc.png'),np.concatenate([np.concatenate(thumbs[i:i+5],1) for i in range(0,30,5)],0))
    valid=[r for r in rows if 'error' not in r and r['LK_D'] is not None]
    z=np.array([r['Z_reference'] for r in valid]);summary=dict(requested=29,accepted=len(valid),accepted_points=[r['point'] for r in valid],
        reference='Archived projected LiDAR depth maps, mean over inner 0.6-radius disk. No new extrinsics or ground truth.',fits={})
    for key in ['circle_D','ellipse_D','LK_D','ECC_D']:
        summary['fits'][key]=fit_metrics(z,np.array([r[key] for r in valid]))
    (OUT/'historical_20251029_comparison.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('SUMMARY',len(valid),{k:(v['r2'],v['group_holdout_depth_rmse']) for k,v in summary['fits'].items()})


if __name__=='__main__':main()
