"""Merge completed, disjoint E38 CPU batch outputs into the main experiment.

No numerical recomputation. Completed data packages are copied inside the
isolated E38 root, with unique dataset/frame/method ownership checked first.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT
import csv
import json
import shutil
from pathlib import Path

ROOT=RUNS_ROOT / 'calibration/20261009_natural_texture_e38'


def read_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def main():
    target=ROOT/'interleaved5'
    sources=[target,ROOT/'family_2026/interleaved5',ROOT/'family_0526_2/interleaved5']
    all_info=[];unique_info={}
    for source in sources:
        for info in json.loads((source/'fits_summary.json').read_text(encoding='utf-8')):
            key=(info['dataset'],info['fold'])
            saved=source/info['dataset']/f"fold{info['fold']}"/'fit_info.json'
            if saved.exists():info['compute_device']=json.loads(saved.read_text(encoding='utf-8')).get('compute_device','unrecorded_previous_fit')
            if key not in unique_info:unique_info[key]=info
            else:
                main_fit=target/info['dataset']/f"fold{info['fold']}"/'fits.npz'
                source_fit=source/info['dataset']/f"fold{info['fold']}"/'fits.npz'
                if main_fit.read_bytes()!=source_fit.read_bytes():raise ValueError('Repeated fold packages differ')
    all_info=list(unique_info.values())
    ids=[(i['dataset'],i['fold']) for i in all_info]
    expected={(ds,f) for ds in ['20251031','20251222','20260524','20260526','20260526_2'] for f in range(5)}
    if len(ids)!=25 or set(ids)!=expected:raise ValueError('Cannot merge incomplete/overlapping fold packages')
    tables={}
    for name in ['photo_per_frame.csv','corner_per_frame.csv']:
        rows_by_key={}
        for source in sources:
            for row in read_rows(source/name):
                key=(row['dataset'],row['key'],row['method'])
                if key in rows_by_key and rows_by_key[key]!=row:raise ValueError('Repeated frame/method rows differ')
                rows_by_key[key]=row
        rows=list(rows_by_key.values())
        tables[name]=rows
    for source in sources[1:]:
        datasets=sorted({i['dataset'] for i in all_info if (source/i['dataset']).is_dir()})
        for ds in datasets:
            destination=target/ds
            if destination.exists():
                for f in range(5):
                    old=destination/f'fold{f}/fits.npz';new=source/ds/f'fold{f}/fits.npz'
                    if old.read_bytes()!=new.read_bytes():raise ValueError('Existing package differs; do not silently overwrite')
            else:shutil.copytree(source/ds,destination)
    for name,rows in tables.items():
        with (target/name).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (target/'fits_summary.json').write_text(json.dumps(all_info,indent=2),encoding='utf-8')
    (target/'merged_packages.json').write_text(json.dumps(dict(sources=list(map(str,sources)),folds=25,
        datasets=sorted({i['dataset'] for i in all_info}),table_rows={name:len(rows) for name,rows in tables.items()},
        compute='1031fold0 CUDA; other formal folds CPU; per-fit device and original batch outputs retained',
        numerical_recalculation=False),indent=2),encoding='utf-8')
    print(json.dumps({'folds':25,'table_rows':{name:len(rows) for name,rows in tables.items()}},indent=2))


if __name__=='__main__':main()
