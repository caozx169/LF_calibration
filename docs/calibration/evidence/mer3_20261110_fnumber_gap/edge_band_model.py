import numpy as np
rng=np.random.default_rng(4)
ps=2.74; p=19.18; f=26.85; L=25e3; N=1.6
z=np.load('runs/mer3_7x7_20261110/decoded_remap_qa/frame_003/gray_views_linear.npz')['gray'].astype(float).reshape(7,7,638,639)
meas=z[...,160:480,160:480].mean(axis=(-1,-2)); meas/=meas[3,3]
n=3_000_000
r0=np.sqrt(rng.random(n)); a=2*np.pi*rng.random(n); rx=(rng.random(n)-.5)*p; ry=(rng.random(n)-.5)*p
R=L/(2*N); X=R*r0*np.cos(a); Y=R*r0*np.sin(a)
edge=np.minimum(p/2-np.abs(rx),p/2-np.abs(ry))      # distance to cell boundary
print('measured axis', np.round(meas[3],2))
for power_out in [1.0,0.45,0.0]:
  for b in [18,22,26.85]:
    fo=np.where(edge<3.0, f/max(power_out,1e-9) if power_out>0 else np.inf, f)   # outer 3um band underpowered
    x=rx+b*((rx-X)/L-rx/fo); y=ry+b*((ry-Y)/L-ry/fo)
    ix=np.round(x/ps).astype(int); iy=np.round(y/ps).astype(int)
    m=(np.abs(ix)<=3)&(np.abs(iy)<=3)
    H=np.zeros((7,7)); np.add.at(H,(iy[m]+3,ix[m]+3),1); H/=H[3,3]
    A=np.c_[np.ones(49),H.ravel()]; coef,*_=np.linalg.lstsq(A,meas.ravel(),rcond=None)
    rms=np.sqrt(np.mean((A@coef-meas.ravel())**2)); rms0=np.sqrt(np.mean((H-meas)**2))
    Xc=[-X[(ix==u)&(iy==0)].mean()/1e3 for u in (1,2,3)]
    ob=(edge<3.0)
    Xo=[-X[(ix==u)&(iy==0)&ob].mean()/1e3 for u in (1,2,3)]
    print(f'outer power {power_out:.2f} b={b:5.2f}: profile={np.round(H[3,3:],2)} rms(no floor)={rms0:.3f} rms(+floor {coef[0]:.2f})={rms:.3f}  X(+1,+2,+3)={np.round(Xc,2)}  outer-band-only X={np.round(Xo,2)}')
