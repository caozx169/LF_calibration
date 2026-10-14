"""E30 synthetic native-shape memory probe; never a depth-accuracy sample."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--gpu',type=int,default=4)
    ap.add_argument('--height',type=int,default=2328)
    ap.add_argument('--width',type=int,default=3111)
    args=ap.parse_args()
    root=Path('/home/disk2/calibration_history_20261009/shape_probe_inputs')
    target=root/'_shape_probe/native_checker.npz'
    target.parent.mkdir(parents=True,exist_ok=True)
    h,w=args.height,args.width
    iy,ix=np.indices((h,w))
    image=np.where(((iy//32+ix//32)%2)>0,200,30).astype(np.uint8)
    views=np.broadcast_to(image,(9,h,w))
    xy=np.array([[w/2,h/2],[w/3,h/3],[w*.7,h*.7]],float)
    np.savez_compressed(target,views=views,xy=xy)
    entry=dict(dataset='_shape_probe',key='synthetic/native_checker',sample_id=f'checker_{h}x{w}',
               input_npz='_shape_probe/native_checker.npz',anchor=False,shape=list(views.shape),dtype='uint8')
    (root/'manifest.json').write_text(json.dumps(dict(entries=[entry],
       boundary='Synthetic checker for model allocation only; never a historical observation or accuracy result'),indent=2))
    out=Path('/home/disk1/LFdisp/data/experiments/calibration_history_20261009/shape_probe_predictions')
    runner=Path(__file__).with_name('history_model_inference_remote.py')
    subprocess.run([sys.executable,'-u',str(runner),'--root',str(root),'--out',str(out),'--gpu',str(args.gpu)],check=True)


if __name__=='__main__':main()
