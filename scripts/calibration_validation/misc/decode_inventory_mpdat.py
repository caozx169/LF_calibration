"""Isolated file-only MPDAT decoding. Never creates/opens a sensor."""

from configs.contracts import RUNS_ROOT, resolve_runtime_path
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(r'D:\BBNC\LF_calibration_v2')
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--groups',nargs='*');ap.add_argument('--worker',type=int);ap.add_argument('--inventory',type=Path,default=RUNS_ROOT / 'calibration/20260930_all_sl/source_inventory.json');args=ap.parse_args()
BASE=args.inventory.parent
inventory=json.loads(args.inventory.read_text(encoding='utf-8'))
items=inventory['decode_candidates']
if args.worker is not None:
    import cv2
    import numpy as np
    import tifffile
    pass
    from algorithms.preprocess.no_scan_preprocess import process_mpdat
    item=items[args.worker];out=resolve_runtime_path(item['output_dir']);out.mkdir(parents=True,exist_ok=True)
    stem=item['key'];paths=[out/(stem+'.png')]+[out/(stem+'_'+c+'.tif') for c in 'xyz']
    if not all(p.exists() for p in paths):
        gray,z,x,y=process_mpdat(item['source_mpdat'])
        assert gray.ndim==2 and x.shape==y.shape==z.shape==gray.shape
        if not cv2.imwrite(str(paths[0]),gray):raise RuntimeError('gray write failed')
        for path,array in zip(paths[1:],[x,y,z]):tifffile.imwrite(path,array)
    result={'source':item,'cache_gray':str(paths[0]),'xyz':[str(p) for p in paths[1:]],
      'coordinates':'X=Xnative,Y=Ynative,Z=1500-Znative; no metric scale change; SDK RemoveBurrps identical to existing process_mpdat',
      'processing_source':str(ROOT/'algorithms/preprocess/no_scan_preprocess.py')+':46-55',
      'device_operation':False,'status':'decoded','sdk_binding':'third_party/PyMps.py / MPSizectorS SDK V2.47; runtime DLL path declared by PyMps.Mpsapi._name'}
    (out/(stem+'_source.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'group':item['group_id'],'key':stem,'status':'decoded'}),flush=True)
else:
    results=[]
    for i,item in enumerate(items):
        if args.groups and item['group_id'] not in args.groups:continue
        p=subprocess.run([sys.executable,'-m','scripts.calibration_validation.misc.decode_inventory_mpdat','--inventory',str(args.inventory),'--worker',str(i)],cwd=ROOT,capture_output=True,text=True,errors='replace')
        row={'group':item['group_id'],'key':item['key'],'returncode':p.returncode,'stdout':p.stdout[-1000:],'stderr':p.stderr[-2000:] if p.returncode else '', 'cache_dir':item['output_dir']}
        results.append(row)
        (BASE/'decode_progress.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(row,ensure_ascii=False),flush=True)
    print('completed',len(results),'failed',sum(x['returncode']!=0 for x in results),flush=True)
