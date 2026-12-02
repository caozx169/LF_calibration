"""Evaluate the exported 20261019 signed-disparity calibration, metres."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def depth_from_disparity(disparity, model_path):
    model=json.loads(Path(model_path).read_text(encoding='utf-8'))['monotone_lookup']
    x=np.asarray(model['disparity_knots_px_per_step'])
    c=np.asarray(model['coefficients_descending_power'])
    d=np.asarray(disparity,dtype=float)
    if not np.isfinite(d).all() or np.any((d<x[0])|(d>x[-1])):
        raise ValueError(f'Signed D must lie in [{x[0]:.12g}, {x[-1]:.12g}] px/step; extrapolation disabled')
    i=np.clip(np.searchsorted(x,d,side='right')-1,0,len(x)-2)
    t=d-x[i]
    return ((c[0,i]*t+c[1,i])*t+c[2,i])*t+c[3,i]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--disparity',type=float,nargs='+',required=True)
    args=p.parse_args()
    print(json.dumps(dict(signed_disparity=args.disparity,range_m=depth_from_disparity(args.disparity,args.model).tolist())))
