"""Measure a target with the candidate checkpoint and its matching calibration."""
from pathlib import Path
from types import SimpleNamespace
import argparse,json,sys,time
import numpy as np
from probe_circle_phase_average import predict_phases


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--candidate',type=Path,required=True);ap.add_argument('--views',type=Path,required=True)
    ap.add_argument('--circle',type=float,nargs=3,required=True,metavar=('CX','CY','RADIUS'))
    ap.add_argument('--mode',choices=['native','mean4','mean16'],default='mean4')
    ap.add_argument('--batch',type=int,default=2);ap.add_argument('--output',type=Path);args=ap.parse_args()
    name={'native':'calibration_21pt.json','mean4':'calibration_21pt_phase4.json','mean16':'calibration_21pt_phase16.json'}[args.mode]
    cal=json.loads((args.candidate/name).read_text());offsets=cal.get('inference_phase_offsets_xy',[[0,0]])
    assert cal['angular_grid']==13 and cal['angular_stride']==1 and cal['B']==0
    views=np.load(args.views)
    if views.shape!=(9,512,512) or views.dtype!=np.float32 or not np.isfinite(views).all():
        raise ValueError('Expected finite float32 white320 cross9 views [9,512,512] from the current 13x13 camera')
    if views.min()<0 or views.max()>1.00001:raise ValueError('Expected the calibrated white320 normalization in [0,1]')
    cx,cy,r=args.circle;dx=max(p[0] for p in offsets);dy=max(p[1] for p in offsets)
    if not (r>0 and cx-.6*r>=0 and cy-.6*r>=0 and cx+.6*r+dx<512 and cy+.6*r+dy<512):
        raise ValueError('The complete target ROI must remain within every translated crop')
    import torch
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    sys.path.insert(0,str(args.repo/'src'))
    from lfdisp.lf.depth_models.lfdisp_v5 import LFDispV5Runtime
    asset=args.repo/'assets/models/lfdisp_v5_20260526_2';runtime=LFDispV5Runtime()
    model,cfg=runtime.load_model(SimpleNamespace(config_path=args.candidate/'hparams.yaml',ckpt_path=args.candidate/'last.ckpt',
        da_ckpt_dir=asset/'da_ckpts',use_visibility='config',gru_iters=None))
    assert cfg.name==cal['model'];model=model.eval().cuda();start=time.perf_counter()
    values,_=predict_phases(model,views,args.circle,args.batch,phase_offsets=offsets)
    d=float(np.mean(values))
    with np.errstate(divide='ignore',invalid='ignore'):z=float(np.divide(cal['A'],d-cal['C']))
    lo,hi=cal['intended_depth_range_m'];finite=bool(np.isfinite(z))
    result=dict(mode=args.mode,disparity=d,depth_m=z if finite else None,
                within_working_range=bool(finite and lo<=z<=hi),phase_count=len(offsets),
                inference_seconds=time.perf_counter()-start,calibration=str(args.candidate/name))
    if args.output:args.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':main()
