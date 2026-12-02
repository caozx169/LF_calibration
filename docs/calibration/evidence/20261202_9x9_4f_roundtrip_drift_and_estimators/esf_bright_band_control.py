"""Change only the bright reference interval in the archived 192-ray ESF integral."""
from time import perf_counter
import cv2
import numpy as np
from dataset import records,tensor,uv,r2,save
cv2.setNumThreads(1)
def paired(f,g,cx,cy,r):
    n=192
    ang=np.arange(n)*2*np.pi/n
    nx,ny=np.cos(ang),np.sin(ang)
    limit=min(10.,max(5.,.42*r));s=np.arange(-limit,limit+1e-6,.20,dtype=np.float32)
    rad=np.r_[r+s,np.linspace(.66*r,.88*r,16)].astype(float)
    # Match core's float32 coordinates at the actual remap grid.
    x=(cx+nx[:,None]*rad).astype("f");y=(cy+ny[:,None]*rad).astype("f")
    mask=np.hypot(*np.meshgrid(np.arange(f.shape[2])-cx,np.arange(f.shape[1])-cy))<=1.38*r
    inside=abs(s)<=limit-1;h=(s<0).astype(float)
    q=[];a=[];b=[];ratio=[]
    for j in np.flatnonzero((r2>0)&(r2<=13)):
        if np.mean(g[j][mask]>=.55)<.80:continue
        profiles=cv2.remap(f[j],x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(float)
        proj=uv[j,0]*nx+uv[j,1]*ny
        for sign in (-1,1):
            sel=sign*proj/np.sqrt(r2[j])>=.70
            v=profiles[sel].mean(axis=0);prof=v[:len(s)]
            dark=np.median(prof[-8:]);old=np.median(prof[:8]);new=np.median(v[len(s):])
            if min(old-dark,new-dark)<1e-4:continue
            q.append(proj[sel].mean());ratio.append((old-dark)/(new-dark))
            for plate,arr in [(old,a),(new,b)]:
                arr.append(np.sum(((prof-dark)/(plate-dark)-h)[inside])*.20)
    return -np.dot(q,a)/np.dot(q,q),-np.dot(q,b)/np.dot(q,q),np.percentile(ratio,[5,50,95])
if __name__=="__main__":
    output=[]
    for row in records():
        f,g,cx,cy,r=tensor(row)
        start=perf_counter();old,new,ratio=paired(f,g,cx,cy,r)
        ms=(perf_counter()-start)*1000
        output.append(dict(key=row["key"],D={"ESF_plateau_only":new},ms={"ESF_plateau_only":ms},legacy=old,
                           old_over_new_plateau_p05_p50_p95=ratio))
    save("esf_measurements.json",output)
    print("Completed paired one-change ESF on",len(output),"stations")

