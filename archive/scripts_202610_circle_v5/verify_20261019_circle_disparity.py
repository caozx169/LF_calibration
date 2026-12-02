"""Numerical checks against known image motions, coordinates, and exported lookup."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import erf

from analyze_20261019_circle_disparity import build_sampling_maps, extract_views, read_mono8
from circle_target_subpixel import locate_disk, measure_disk
from circle_depth_lookup import depth_from_disparity


def verify(run, first_raw=None):
    rng=np.random.default_rng(14);yy,xx=np.mgrid[:256,:256]
    def disk(cx,cy):
        radius=np.hypot(xx-cx,yy-cy)
        a=3+24*.5*(1-erf((radius-78)/np.sqrt(2)))
        a[((abs(xx-cx)<7)&(abs(yy-cy)<60))|((abs(yy-cy)<7)&(abs(xx-cx)<60))]=3
        return a+rng.normal(0,.15,a.shape)
    ref=measure_disk(disk(126.3,127.7),[126,128,78]);errs=[]
    for dx,dy in [(.03,-.03),(.2,.45),(-.4,.7),(0.,0.)]:
        m=measure_disk(disk(126.3+dx,127.7+dy),[126,128,78])
        e=np.array([m['cx']-ref['cx']-dx,m['cy']-ref['cy']-dy])
        assert m['valid'] and np.max(abs(e))<.025
        errs.append(e.tolist())
    # Native y/x convention and angular motion are independently observable on
    # a sensor image with a known linear intensity ramp.
    gy,gx=np.mgrid[12:65:13,13:80:13]
    grid=np.stack([gy,gx],axis=-1).astype(np.float32)
    mx,my,*_=build_sampling_maps(grid)
    y,x=np.mgrid[:80,:100]
    image=(2*y+3*x).astype(np.float32)
    stack=extract_views(image,mx,my)
    assert np.allclose(stack[4],2*gy+3*gx)
    assert np.allclose(stack[0]-stack[4],-4)
    assert np.allclose(stack[8]-stack[4],4)
    assert np.allclose(stack[2]-stack[4],-6)
    assert np.allclose(stack[6]-stack[4],6)
    centers=np.load(run/'mla_centers_ideal.npy')
    assert centers.shape==(537,717,2)
    assert centers[...,0].min()>=6 and centers[...,0].max()<6994
    assert centers[...,1].min()>=6 and centers[...,1].max()<9338
    det=np.load(run/'circle_detections.npy')
    assert det.shape==(21,5,9,6) and np.all(det[...,5]==1)
    assert np.isfinite(det).all() and det[...,3].min()>=.85 and det[...,4].max()<1
    manifest=json.loads((run/'source_manifest.json').read_text(encoding='utf-8'))
    assert len(manifest['frames'])==105 and len(set(r['source'] for r in manifest['frames']))==105
    assert {p:sum(r['point']==p for r in manifest['frames']) for p in range(1,22)}=={p:5 for p in range(1,22)}
    model=json.loads((run/'depth_model.json').read_text(encoding='utf-8'))['monotone_lookup']
    knots=np.array(model['disparity_knots_px_per_step']);truth=np.array(model['depth_knots_m'])
    x=np.linspace(knots.min(),knots.max(),2001)
    z=depth_from_disparity(x,run/'depth_model.json')
    assert np.all(np.diff(z)<0)
    assert np.max(abs(depth_from_disparity(knots,run/'depth_model.json')-truth))<1e-10
    parity=np.max(abs(z-PchipInterpolator(knots,truth)(x)))
    assert parity<1e-10
    for bad in [knots.min()-.001,knots.max()+.001,float('nan')]:
        try:depth_from_disparity(bad,run/'depth_model.json')
        except ValueError:continue
        raise AssertionError('Out-of-range/nonfinite disparity was accepted')
    # Repeat an actual RAW measurement locally to check the remote reduction.
    raw_path=Path(first_raw) if first_raw is not None else Path(manifest['frames'][0]['source'])
    mx,my,*_=build_sampling_maps(centers)
    views=extract_views(read_mono8(raw_path),mx,my)
    seed=locate_disk(views[4]);local=np.array([[m['cx'],m['cy']] for m in [measure_disk(v,seed) for v in views]])
    remote_delta=float(np.max(abs(local-det[0,0,:,:2])))
    assert remote_delta<1e-5
    result=dict(status='PASS',synthetic_translation_component_errors_px=errs,
                synthetic_max_component_error_px=float(np.max(abs(np.array(errs)))),
                native_yx_and_angular_sign='PASS',full13_angular_margin_inside_sensor=True,
                accepted_detection_count=945,unique_source_frames=105,
                pchip_coefficients_parity_max_m=float(parity),pchip_monotonicity='PASS',
                out_of_range_rejected=True,local_remote_first_RAW_center_max_difference_px=remote_delta)
    (run/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--first-raw',type=Path,help='Optional local copy of the first RAW for remote/local parity')
    args=p.parse_args();verify(args.run,args.first_raw)
