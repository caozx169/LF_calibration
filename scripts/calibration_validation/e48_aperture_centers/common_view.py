"""Decompose frozen paired core9 detections; no refit or candidate selection."""
from pathlib import Path
import numpy as np

from scripts.calibration_validation.e48_aperture_centers.white_centers import ROOT,NAMES
from scripts.calibration_validation.common.mla_local_refine_e40 import dump,csvwrite


def main():
    rows=[]
    for path in sorted((ROOT/'scene/20251222').rglob('*_observations.npz')):
        with np.load(path,allow_pickle=False) as saved:
            assert saved['variants'].astype(str).tolist()==NAMES
            uv=saved['uv_vu'];center=int(np.flatnonzero(np.all(uv==0,axis=1))[0])
            sides=np.flatnonzero(np.any(uv!=0,axis=1))
            kind=str(saved['set_type']);key=str(saved['key'])
            if kind=='checker':
                xy=saved['corner_xy'].copy();valid=saved['corner_valid'].copy()
            else:
                xy=saved['side_xy'].copy();valid=saved['valid'].copy()
                xy[:,center]=saved['center_xy'];valid[:,center]=saved['center_transport_valid']
        xy=xy.astype(np.float64)
        n=xy.shape[2]
        for v,name in enumerate(NAMES[1:],1):
            good=valid[0].all(0)&valid[v].all(0)
            delta=xy[v][:,good]-xy[0][:,good]
            assert np.isfinite(delta).all()
            shared=delta.mean(0)
            relative=delta-shared[None]
            total=float(np.sum(delta**2))
            common=float(9*np.sum(shared**2))
            residual=float(np.sum(relative**2))
            assert np.isclose(total,common+residual,rtol=1e-9,atol=1e-10)
            disparity_change=delta[sides]-delta[center]
            norm=np.linalg.norm(uv[sides],axis=1)
            rows.append(dict(key=key,set_type=kind,variant=name,requested_points=n,
                             common_all9_points=int(good.sum()),total_energy_px2=total,
                             common_energy_px2=common,relative_energy_px2=residual,
                             relative_disparity_energy_px2=float(np.sum(disparity_change**2)),
                             relative_per_step_energy_px2=float(np.sum((disparity_change/norm[:,None,None])**2))))
    assert sum(r['set_type']=='checker' for r in rows)==43*5
    assert sum(r['set_type']=='real' for r in rows)==107*5
    summary=[]
    for kind in ['checker','real']:
        for name in NAMES[1:]:
            selected=[r for r in rows if r['set_type']==kind and r['variant']==name]
            n=sum(r['common_all9_points'] for r in selected)
            total=sum(r['total_energy_px2'] for r in selected)
            summary.append(dict(set_type=kind,variant=name,frames=len(selected),
                requested_points=sum(r['requested_points'] for r in selected),common_all9_points=n,
                common_energy_fraction=sum(r['common_energy_px2'] for r in selected)/total if total else None,
                detected_shift_vector_rms_px=(total/(9*n))**.5 if n else None,
                relative_disparity_vector_rms_px=(sum(r['relative_disparity_energy_px2'] for r in selected)/(8*n))**.5 if n else None,
                relative_per_step_vector_rms_px=(sum(r['relative_per_step_energy_px2'] for r in selected)/(8*n))**.5 if n else None))
    out=ROOT/'synthesis'
    csvwrite(out/'common_view_per_frame.csv',rows)
    dump(out/'common_view_summary.json',dict(results=summary,
        units='Decoded native LF image pixels, not raw sensor pixels; vector RMS, not component RMS.',
        support='Each candidate and current both valid in all nine views; pair-specific physical point sets.',
        estimator='Pooled point energy of nine-view mean shift / total detection-shift energy; orthogonal decomposition checked.',
        interpretation='Common shifts cancel algebraically in side-center disparity. This does not prove remaining shifts are optical error or absorbed by field.'))
    for r in summary:print(r)


if __name__=='__main__':main()
