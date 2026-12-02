# 2026-11-16: superseded by scripts/tools/mer3_mixing_model.ray_white. The column that scaled the baseline by
# I/(I+offset), i.e. treated un-focused light as zero-parallax, was removed: docs/calibration/errata.md ER-02.
# The fitted constant is a nuisance offset, not a share of the light (ER-01).
import numpy as np
rng=np.random.default_rng(2)
ps=2.74; p=19.18; f=26.85; L=25e3
meas=np.array([[0.27,0.26,0.34,0.38,0.32,0.28,0.28],[0.25,0.3,0.5,0.6,0.48,0.31,0.27],[0.29,0.48,0.77,0.89,0.77,0.46,0.32],[0.33,0.59,0.89,1.,0.9,0.55,0.36],[0.3,0.47,0.76,0.89,0.75,0.44,0.32],[0.27,0.32,0.5,0.59,0.46,0.31,0.28],[0.28,0.28,0.34,0.37,0.33,0.29,0.29]])
n=3_000_000
r0=np.sqrt(rng.random(n)); a=2*np.pi*rng.random(n); rx=(rng.random(n)-.5)*p; ry=(rng.random(n)-.5)*p
for N in [1.57,1.65]:
  R=L/(2*N); X=R*r0*np.cos(a); Y=R*r0*np.sin(a)
  for b in np.arange(12,27.9,2.0):
    x=rx+b*((rx-X)/L-rx/f); y=ry+b*((ry-Y)/L-ry/f)
    ix=np.round(x/ps).astype(int); iy=np.round(y/ps).astype(int)
    m=(np.abs(ix)<=3)&(np.abs(iy)<=3)
    Hm=np.zeros((7,7)); np.add.at(Hm,(iy[m]+3,ix[m]+3),1); Hm/=Hm[3,3]
    A=np.c_[np.ones(49),Hm.ravel()]; coef,*_=np.linalg.lstsq(A,meas.ravel(),rcond=None)
    rms=np.sqrt(np.mean((A@coef-meas.ravel())**2))
    pure=[]
    for u in (1,2,3):
        s=(ix==u)&(iy==0); Xc=-X[s].mean()/1e3 if s.sum() else 0
        pure.append(Xc)
    c0=(ix==0)&(iy==0); foot=X[c0].std()/X.std()
    print(f'F{N} b={b:4.1f} whiteRMS={rms:.3f} offset={coef[0]:.2f} X+1/+2/+3={np.round(pure,2)} footprint(c/full)={foot:.2f}')
