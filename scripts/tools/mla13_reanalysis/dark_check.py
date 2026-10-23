import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
tee("dark_check.txt")
import numpy as np, glob, sys
from pathlib import Path
from analyze_20261019_circle_disparity import read_mono8
wm=np.load(ROOT / 'runs/20261020_recalibration/source_raw/white_mean.npy',mmap_mode='r')
print('white1020 mean', float(np.mean(wm[::7,::7])), 'pcts', np.percentile(wm[::3,::3],[0.001,0.01,0.1,1,5,50,99]))
ws=sorted(glob.glob(str(ROOT)+'/runs/20261019_circle_disparity/source_white/*.raw'))
w=read_mono8(Path(ws[0]))
print('white1019 frame pcts', np.percentile(w[::3,::3],[0.001,0.01,0.1,1,5,50,99]), 'hist0-10', np.bincount(w.ravel(),minlength=256)[:12])
for g in ['01','21','45']:
    f=sorted(glob.glob(str(ROOT)+f'/runs/20261020_recalibration/source_raw/{g}/*.raw'))[0]
    im=read_mono8(Path(f))
    print(g,'pcts',np.percentile(im,[0.001,0.01,0.1,1,5,50]),'hist0-12',np.bincount(im.ravel(),minlength=256)[:13], 'sat', float(np.mean(im>=255)))
# exposure ladder recorded by the 10/20 fixed-target sequence (scene changes between blocks)
import json, collections
man = json.load(open(ROOT / 'runs/20261020_recalibration/exposure_20261020T112016Z/manifest.json', encoding='utf-8'))
blk = collections.defaultdict(list)
for f in man['frames']:
    blk[(f['block'], f['exposure_us'] / 1000)].append(f['raw_mean_dn'])
means = {k: float(np.mean(v)) for k, v in sorted(blk.items())}
print('block means (block, ms) -> DN', {f'{k[0]}:{k[1]:.0f}ms': round(v, 2) for k, v in means.items()})
r1 = means[(2, 100.0)] / means[(3, 50.0)]; r2 = means[(5, 100.0)] / means[(4, 50.0)]
print('100/50 ms mean ratio, adjacent blocks: %.3f and %.3f -> pure-gamma exponent %.3f and %.3f' % (r1, r2, np.log2(r1), np.log2(r2)))
