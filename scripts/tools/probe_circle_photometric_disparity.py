"""Independent cross-texture alignment with continuous cubic sampling.

Fits a scalar light-field disparity plus per-view affine brightness, using
gradient pixels inside the disk. This is an observer comparison, not dense GT.
"""
from pathlib import Path
import argparse,json,time
import numpy as np
import cv2
from scipy.ndimage import spline_filter,map_coordinates
from scipy.optimize import minimize_scalar

OFFSETS=np.array([[-2,0],[-1,0],[0,-2],[0,-1],[0,0],[0,1],[0,2],[1,0],[2,0]])


def measure(stack,circle,stride,sigma=0.):
    if sigma:
        stack=np.stack([cv2.GaussianBlur(v,(0,0),sigma) for v in stack])
    cx,cy,rad=circle;yy,xx=np.indices(stack.shape[-2:]);ref=stack[4]
    gx=cv2.Sobel(ref,cv2.CV_32F,1,0,ksize=3,scale=1/8)
    gy=cv2.Sobel(ref,cv2.CV_32F,0,1,ksize=3,scale=1/8)
    mag=np.hypot(gx,gy);valid=((xx-cx)**2+(yy-cy)**2<(.65*rad)**2)&(mag>.012)
    sy,sx=np.nonzero(valid);assert len(sy)>80
    reference=ref[valid].astype(np.float64)
    source=[spline_filter(v,order=3) for v in stack]
    def objective(d,views):
        loss=[];rms=[]
        for v in views:
            dv,du=OFFSETS[v]*stride
            values=map_coordinates(source[v],[sy-d*dv,sx-d*du],order=3,prefilter=False,mode='reflect')
            weights=np.ones_like(values)
            for _ in range(2):
                weights/=weights.sum();vm=np.sum(weights*values);rm=np.sum(weights*reference)
                slope=np.sum(weights*(values-vm)*(reference-rm))/max(np.sum(weights*(values-vm)**2),1e-10)
                residual=slope*values+(rm-slope*vm)-reference
                weights=np.minimum(1.,.025/np.maximum(abs(residual),1e-10))
            u=abs(residual);loss.append(np.mean(np.where(u<.025,.5*u*u,.025*(u-.0125))))
            rms.append(np.sqrt(np.mean(residual**2)))
        return float(np.mean(loss)),float(np.mean(rms))
    fits={}
    for name,views in [('all',[0,1,2,3,5,6,7,8]),('horizontal',[2,3,5,6]),('vertical',[0,1,7,8])]:
        result=minimize_scalar(lambda d:objective(d,views)[0],bounds=(-.8,.8),method='bounded',options={'xatol':1e-7})
        assert result.success
        fits[name]=dict(D=float(result.x),loss=float(result.fun),photometric_rms=objective(result.x,views)[1])
    fits['edge_pixels']=len(sy)
    return fits


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--inputs',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--strides',type=int,nargs='+',default=[1,2,3])
    ap.add_argument('--sigma',type=float,default=0.)
    ap.add_argument('--repeats',type=int,nargs='+',default=[1]);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    rows=json.loads((args.inputs/'results.json').read_text())['rows'];output=[]
    for r in rows:
        if r['mode']!='selected_step' or r['stride'] not in args.strides or r['repeat'] not in args.repeats:continue
        p,rep,k=r['point'],r['repeat'],r['stride'];start=time.perf_counter()
        stack=np.load(args.inputs/f'inputs/stride{k}/{p:02d}_{rep:02d}.npy')
        fits=measure(stack,r['circle_crop_xy_radius'],k,args.sigma)
        output.append(dict(point=p,repeat=rep,stride=k,Z_m=r['Z_m'],fits=fits,seconds=time.perf_counter()-start))
        print(p,rep,k,round(fits['all']['D'],6),round(time.perf_counter()-start,2),flush=True)
    (args.out/'photometric_disparity.json').write_text(json.dumps(dict(rows=output,sigma=args.sigma,
        method='Cubic image alignment on disk-interior gradient pixels, Huber residuals and per-view gain/offset; actual 13x13 offsets'),indent=2),encoding='utf-8')
    print('COMPLETE',len(output),flush=True)


if __name__=='__main__':main()
