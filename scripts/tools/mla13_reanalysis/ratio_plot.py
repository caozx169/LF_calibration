import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
HALF=9.75; ext=[-HALF,HALF,HALF,-HALF]
gb=-HALF+.25*(np.arange(78)+.5)
names=[a+b for a in 'TMB' for b in 'LCR']
fig,axs=plt.subplots(3,6,figsize=(20,10))
for k,n in enumerate(names):
    a=np.load(f'{OUT}/w19_{n}.npy'); b=np.load(f'{OUT}/w20_{n}.npy')
    cell=(np.abs(gb)<=6.5)
    R=(b/np.nanmean(b[np.ix_(cell,cell)]))/(a/np.nanmean(a[np.ix_(cell,cell)]))-1
    odd_x=(R-R[:,::-1])/2; odd_y=(R-R[::-1,:])/2
    ax=axs[k//3, 2*(k%3)]; im=ax.imshow(R,extent=ext,cmap='coolwarm',vmin=-.25,vmax=.25); ax.set_title(n+' W20/W19-1')
    for q in (-6.5,6.5): ax.axhline(q,color='k',lw=.4); ax.axvline(q,color='k',lw=.4)
    ax=axs[k//3, 2*(k%3)+1]
    sel=np.abs(gb)<=.5
    ax.plot(gb, np.nanmean(R[sel,:],axis=0),label='along x (|y|<.5)')
    ax.plot(gb, np.nanmean(R[:,sel],axis=1),label='along y (|x|<.5)')
    ax.axvline(-6.5,color='k',lw=.4); ax.axvline(6.5,color='k',lw=.4); ax.axhline(0,color='k',lw=.4); ax.set_ylim(-.35,.35); ax.legend(fontsize=7); ax.set_title(n+' profiles')
fig.tight_layout(); fig.savefig(str(OUT)+'/ratio.png',dpi=65)
