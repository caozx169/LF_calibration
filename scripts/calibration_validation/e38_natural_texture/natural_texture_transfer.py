"""E38 cross-batch field transfer with explicit coordinate changes.

Source fields are checker-only joint fits ensembled over the five original
checker training folds. Target A/C is refitted only on target checker data;
all target natural scenes remain outside fitting. Mirror/lens differences are
retained as optical-state conditions, not treated as removable by coordinates.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
from scripts.calibration_validation.common.texture_sl_corner_bridge import sample_field,fit_global_curve
from scripts.calibration_validation.common.natural_texture_tracker import cached_track_frame,evaluate,reflect_field_and_views

ROOT=RUNS_ROOT / 'calibration/20261009_natural_texture_e38'
PAIRS=[("20251031","20251222"),("20251222","20251031"),
       ("20260526","20260526_2"),("20260526_2","20260526")]


def load_packet(path):
    packet=dict(np.load(path,allow_pickle=False));uv=packet['uv_vu'];sel=np.flatnonzero(np.sum(uv**2,1)>0)
    packet['uv_vu']=uv[sel];packet['side_xy']=packet['side_xy'][sel];packet['valid']=packet['valid'][sel]
    return packet


def ensemble(root,ds):
    fits=[dict(np.load(root/'interleaved5'/ds/f'fold{f}'/'fits.npz')) for f in range(5)]
    return np.mean([f['checker_joint__field'] for f in fits],axis=0)


def curve_on_fixed_field(packet,field):
    corrected=dict(packet)
    offset=sample_field(field,packet['side_xy'],packet['image_shape_hw'])
    corrected['side_xy']=packet['side_xy']-offset
    curve=fit_global_curve(corrected,np.ones(len(packet['depth_mm']),bool))
    return dict(field=field,A=curve['A'],C=curve['C'])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args();root=args.root
    manifest=json.loads((root/'inputs/manifest.json').read_text(encoding='utf-8'))
    conditions=json.loads((root/'transfer/parameter_conditions.json').read_text(encoding='utf-8'))
    config={c['dataset']:c for c in conditions['configs']}
    rows,records,summary=[],[],[]
    for source,target in PAIRS:
        source_packet=load_packet(root/'inputs'/source/'corner_packet.npz')
        target_packet=load_packet(root/'inputs'/target/'corner_packet.npz')
        source_field=ensemble(root,source);own_field=ensemble(root,target)
        flip_w=config[source]['flip_w']!=config[target]['flip_w']
        flip_h=config[source]['flip_h']!=config[target]['flip_h']
        field=reflect_field_and_views(source_field,source_packet['uv_vu'],target_packet['uv_vu'],flip_w=flip_w,flip_h=flip_h)
        if tuple(source_packet['image_shape_hw'])!=tuple(target_packet['image_shape_hw']):
            raise ValueError('These declared four pairs should share a native image grid; do not silently resize fields')
        methods={name:curve_on_fixed_field(target_packet,f) for name,f in [('raw',np.zeros_like(field)),('target_checker_field',own_field),('source_checker_field',field)]}
        note=dict(source=source,target=target,flip_w=flip_w,flip_h=flip_h,
          optical_condition='Same user-bound hardware, mirror/scan condition differs' if target in ['20251031','20251222'] else 'Same user-bound camera/MLA,25mm versus50mm lens',
          source_field='mean of five source checker-only joint folds; no source natural images used',
          target_curve='all source-bound target checker corners only; natural never fitted',
          fits={m:{'A':float(v['A']),'C':float(v['C'])} for m,v in methods.items()})
        records.append(note)
        frames=[f for f in manifest['frames'] if f['dataset']==target and f['set_type']=='real']
        for frame in frames:
            packet,_,_=cached_track_frame(frame,root)
            values=evaluate(packet,methods)
            rows.extend([dict(source=source,target=target,key=frame['key'],group=frame['set'],**v) for v in values])
        for group in sorted({f['set'] for f in frames}):
            subset=[r for r in rows if r['source']==source and r['target']==target and r['group']==group]
            baseline={r['key']:r['depth_mae_mm'] for r in subset if r['method']=='raw'}
            own={r['key']:r['depth_mae_mm'] for r in subset if r['method']=='target_checker_field'}
            for method in methods:
                selected=[r for r in subset if r['method']==method and r['depth_mae_mm'] is not None]
                values=np.array([r['depth_mae_mm'] for r in selected]);d=values-np.array([baseline[r['key']] for r in selected])
                do=values-np.array([own[r['key']] for r in selected])
                summary.append(dict(source=source,target=target,group=group,method=method,n=len(selected),mae_mm=float(values.mean()),
                    mean_minus_raw=float(d.mean()),wins_vs_raw=int(np.sum(d<0)),
                    p_vs_raw=1. if not np.any(d) else float(wilcoxon(d).pvalue),
                    mean_minus_own=float(do.mean()),wins_vs_own=int(np.sum(do<0)),
                    p_vs_own=1. if not np.any(do) else float(wilcoxon(do).pvalue),
                    detected_points=sum(r['detected_points'] for r in selected),common_points=sum(r['common_points'] for r in selected),
                    invalid_inverse=sum(r['invalid_inverse'] for r in selected)))
        print(f'transferred {source} -> {target}',flush=True)
    with (root/'transfer/per_frame.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (root/'transfer/results.json').write_text(json.dumps(dict(protocol=records,results=summary),ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
