"""Apply a paired 1020 calibration to a new RAW, without a reference distance."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from analyze_20261019_circle_disparity import read_mono8,build_sampling_maps,extract_views,VIEW_OFFSETS
from analyze_20261020_recalibration import locate_anywhere
from circle_target_subpixel import measure_disk
from probe_circle_v5 import crop_origin
from probe_circle_phase_average import predict_phases


class TargetMeter:
    """Reuse the verified preprocessing and keep the network resident for a viewer."""

    def __init__(self, calibration, repo=Path('D:/LFdisp_repro_20260924/bundle')):
        self.path=Path(calibration);self.repo=Path(repo)
        self.cal=json.loads(self.path.read_text(encoding='utf-8'));self.model=None
        centers=np.load(self.cal['centers_file'])
        assert list(centers.shape[:2])==self.cal['view_shape_hw']
        self.mx,self.my,*_=build_sampling_maps(centers)
        self.gain=None
        if self.cal['method']!='circle_pchip':
            white=extract_views(np.load(self.cal['white_file']),self.mx,self.my)
            scale=float(np.percentile(white[white>0],99.95))
            gain=np.clip(white/(scale+1e-6),0,1)
            self.gain=np.maximum(np.maximum(gain,.8*gain[4:5]),1e-6)

    def load_model(self):
        if self.model is not None or self.cal['method']=='circle_pchip':return
        import torch
        torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        sys.path.insert(0,str(self.repo/'src'))
        from lfdisp.lf.depth_models.lfdisp_v5 import LFDispV5Runtime
        cal=self.cal
        model,cfg=LFDispV5Runtime().load_model(SimpleNamespace(config_path=Path(cal['config']),ckpt_path=Path(cal['checkpoint']),
              da_ckpt_dir=self.repo/'assets/models/lfdisp_v5_20260526_2/da_ckpts',use_visibility='config',gru_iters=None))
        assert cfg.name=='V5View81PB';self.model=model.eval().cuda()

    def preview(self, raw, target=None):
        # Preview uses uint8 interpolation for speed; inference retains float32 sampling.
        view=cv2.remap(raw,self.mx[4],self.my[4],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        if self.gain is not None:view=np.rint(np.clip(view/self.gain[4]/320,0,1)*255).astype(np.uint8)
        view=cv2.cvtColor(view,cv2.COLOR_GRAY2BGR)
        if target is not None:
            cx,cy,rad=target;center=(round(cx),round(cy))
            cv2.circle(view,center,round(rad),(0,200,255),2,cv2.LINE_AA)
            cv2.circle(view,center,round(.6*rad),(70,230,100),2,cv2.LINE_AA)
            cv2.drawMarker(view,center,(70,230,100),cv2.MARKER_CROSS,12,1)
        return view

    def measure(self, raw, raw_path='', on_detect=None):
        if raw.shape!=(7000,9344) or raw.dtype!=np.uint8:raise ValueError('Expected 9344x7000 Mono8 RAW')
        cal=self.cal;views=extract_views(raw,self.mx,self.my)
        target=locate_anywhere(views[4]);cx,cy,rad=[target[k] for k in ['cx','cy','radius']]
        if on_detect is not None:on_detect([cx,cy,rad])
        if cal['method']=='circle_pchip':
            measured=[measure_disk(v,[cx,cy,rad]) for v in views];assert all(r['valid'] for r in measured)
            xy=np.array([[r['cx'],r['cy']] for r in measured]);offsets=np.asarray(VIEW_OFFSETS)[:,::-1]
            d=-float(np.sum((xy-xy[4])*offsets)/np.sum(offsets**2))
            if not min(cal['disparity_knots'])<=d<=max(cal['disparity_knots']):
                raise ValueError('Disparity is outside the calibrated circle lookup; extrapolation is disabled')
            z=float(1/PchipInterpolator(cal['disparity_knots'],cal['inverse_distance_knots'],extrapolate=False)(d))
        else:
            d,z=self._model_measure(views,cx,cy,rad)
        if not np.isfinite(z) or z<=0:raise ValueError('Invalid depth')
        point=np.array([cx/(views.shape[2]-1),cy/(views.shape[1]-1)])
        lo,hi=np.array(cal['training_field_box_xy'])
        return dict(method=cal['method'],raw=str(raw_path),calibration=str(self.path),
            target_full_xy_radius=[cx,cy,rad],disparity=d,depth_m=z,
            within_training_field_box=bool(np.all((point>=lo)&(point<=hi))),
            within_intended_19p5_20p5m=bool(19.5<=z<=20.5),
            note='Range and field flags indicate coverage, not an accuracy certificate. No reference distance enters inference.')

    def _model_measure(self, views, cx, cy, rad):
        cal=self.cal
        normalized=np.clip(views/self.gain/320,0,1);x0,y0=crop_origin(cx,cy,*views.shape[1:])
        stack=np.ascontiguousarray(normalized[:,y0:y0+512,x0:x0+512],dtype=np.float32)
        circle=[cx-x0,cy-y0,rad]
        if min(circle[0]-.6*rad,circle[1]-.6*rad,511-circle[0]-.6*rad-3,511-circle[1]-.6*rad-3)<0:
            raise ValueError('Complete ROI does not fit in every inference phase')
        self.load_model()
        values,_=predict_phases(self.model,stack,circle,2,phase_offsets=cal['inference_offsets_xy'])
        d=float(np.mean(values));xn=cx/(views.shape[2]-1)
        z=float(cal['A']/(d-cal['C']-cal.get('Bx',0)*(xn-.5)))
        return d,z


def main():
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--calibration',type=Path,required=True);p.add_argument('--output',type=Path)
    p.add_argument('--repo',type=Path,default=Path('D:/LFdisp_repro_20260924/bundle'))
    args=p.parse_args();cv2.setNumThreads(2)
    result=TargetMeter(args.calibration,args.repo).measure(read_mono8(args.raw),args.raw)
    if args.output:args.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':main()
