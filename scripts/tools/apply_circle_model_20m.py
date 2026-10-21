"""Convert the specified V5 ROI statistic using a saved local calibration."""
from pathlib import Path
import argparse,json
import numpy as np


def convert(disparity,calibration):
    d=np.asarray(disparity,float)
    with np.errstate(divide='ignore',invalid='ignore'):
        z=calibration['A']/(d-calibration['C'])
    lo,hi=calibration['intended_depth_range_m']
    qualified=np.isfinite(z)&(z>=lo)&(z<=hi)
    return z,qualified


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--calibration',type=Path,required=True)
    ap.add_argument('--disparity',type=float,nargs='+',required=True);args=ap.parse_args()
    calibration=json.loads(args.calibration.read_text(encoding='utf-8'));z,ok=convert(args.disparity,calibration)
    print(json.dumps([dict(disparity=d,depth_m=float(v) if np.isfinite(v) else None,within_working_range=bool(q))
                      for d,v,q in zip(args.disparity,z,ok)],indent=2,allow_nan=False))
