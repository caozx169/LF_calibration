import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
P=str(ROOT)+'/runs/20261021_13x13_white_mixing/'
HALF=9.75; ext=[-HALF,HALF,HALF,-HALF]
fig,axs=plt.subplots(3,4,figsize=(14,10))
names=[a+b for a in 'TMB' for b in 'LCR']
for ax,n in zip(axs.ravel(),names+['scene_p01','scene_p07','scene_p09']):
    f=P+('white_microimage_%s.npy'%n if not n.startswith('scene') else 'scene_microimage_%s.npy'%n[6:])
    mi=np.load(f); mi=mi/np.nanmax(mi)
    ax.imshow(mi,extent=ext,cmap='gray',vmin=0,vmax=1)
    for k in (-6.5,6.5): ax.axhline(k,color='r',lw=.5); ax.axvline(k,color='r',lw=.5)
    ax.add_patch(plt.Circle((0,0),6.5,fill=False,color='c',lw=.6))
    ax.set_title(n)
fig.tight_layout(); fig.savefig(OUT / 'zones.png',dpi=80)
