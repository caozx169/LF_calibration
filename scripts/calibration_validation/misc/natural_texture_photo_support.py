"""E38 fixed common in-image support follow-up for actual boundary queries.

Reuses the deterministic primary pixel sampling and saved fitted parameters.
No new optimization; drops only pixels outside any method/view, reports loss,
and evaluates every method on that one common domain.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT
import csv
import json
from pathlib import Path
import numpy as np
import torch
from scripts.calibration_validation.common.natural_texture_experiment import prepare_data,load_fits
from scripts.calibration_validation.common.texture_sl_experiment import sampled_images,photo_scores

ROOT=RUNS_ROOT / 'calibration/20261009_natural_texture_e38'


def main():
    torch.set_num_threads(8)
    manifest=json.loads((ROOT/'inputs/manifest.json').read_text(encoding='utf-8'))
    dataset='20251222'
    packet=dict(np.load(ROOT/'inputs'/dataset/'corner_packet.npz'))
    selected=np.sum(packet['uv_vu']**2,1)>0
    packet['uv_vu']=packet['uv_vu'][selected];packet['side_xy']=packet['side_xy'][selected];packet['valid']=packet['valid'][selected]
    keys=set(packet['frame_keys'].astype(str))
    frames=[f for f in manifest['frames'] if f['dataset']==dataset and (f['set_type']=='real' or f['key'] in keys)]
    frames.sort(key=lambda f:(f['set'],int(f['key'].rsplit('/',1)[-1])))
    data=prepare_data(frames,'cpu',96,38);h,w=data['shape_hw']
    rows=[]
    for fold in range(5):
        directory=ROOT/'interleaved5'/dataset/f'fold{fold}'
        fits=load_fits(directory/'fits.npz',packet)
        info=json.loads((directory/'fit_info.json').read_text(encoding='utf-8'));test=set(info['test_image_keys'])
        inside=data['valid'].clone();samples={}
        with torch.no_grad():
            for method,fit in fits.items():
                field=torch.as_tensor(fit['field'],dtype=torch.float32)
                sampled,query=sampled_images(data,field,fit['A'],fit['C']);samples[method]=sampled
                ok=(query[...,0]>=1)&(query[...,0]<=w-2)&(query[...,1]>=1)&(query[...,1]<=h-2)
                inside &= ok.all(1)
            for method,sampled in samples.items():
                score=photo_scores(sampled,data['ref'],inside)
                for i,frame in enumerate(frames):
                    if frame['key'] not in test:continue
                    rows.append(dict(dataset=dataset,fold=fold,key=frame['key'],set=frame['set'],method=method,
                        primary_pixels=int(data['valid'][i].sum()),common_inside_pixels=int(inside[i].sum()),
                        affine_l1_common_inside=float(score['affine_l1'][i].mean()),ncc_common_inside=float(score['ncc'][i].mean())))
    target=ROOT/'photo_support';target.mkdir(exist_ok=True)
    with (target/'1222_per_frame.csv').open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summaries=[]
    for group in sorted({r['set'] for r in rows}):
        for method in sorted(fits):
            sub=[r for r in rows if r['set']==group and r['method']==method]
            summaries.append(dict(group=group,method=method,n=len(sub),
                primary_pixels=sum(r['primary_pixels'] for r in sub),
                common_inside_pixels=sum(r['common_inside_pixels'] for r in sub),
                mean_affine_l1=float(np.mean([r['affine_l1_common_inside'] for r in sub]))))
    (target/'summary.json').write_text(json.dumps(dict(results=summaries,
       scope='Fixed all-method/view in-image test support; reference/parameters unchanged; only1222 had <100% query coverage in primary table.'),indent=2),encoding='utf-8')
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':main()
