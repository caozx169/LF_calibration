"""Make representative SL intensity previews for unknown raw groups; file SDK only."""

from configs.contracts import RUNS_ROOT, resolve_runtime_path
import argparse,json,subprocess,sys,shutil
from pathlib import Path
ROOT=Path(r'D:\BBNC\LF_calibration_v2')
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--worker',type=int);ap.add_argument('--inventory',type=Path,default=RUNS_ROOT / 'calibration/20260930_all_sl/source_inventory.json');a=ap.parse_args();BASE=a.inventory.parent
d=json.loads((BASE/'source_inventory.json').read_text(encoding='utf-8'))
out=BASE/'source_previews/raw_unknown';out.mkdir(parents=True,exist_ok=True)
jobs=[]
for g in d['raw_groups']:
    if g['scope_class']=='checkerboard_candidate_by_name' or g['possible_duplicate_of']:continue
    if g['dataset_folder'] in ['20240925','20241008']:continue
    dirs=sorted(Path(x) for x in g['source_directories'])
    for idx in sorted(set([0,len(dirs)//2,len(dirs)-1])):
        files=sorted(dirs[idx].glob('*.mpdat'))
        if files:jobs.append({'group':g['id'],'source':str(files[0]),'selection':idx,'directory_count':len(dirs),
            'output':str(out/(g['id']+'__'+str(idx)+'.png'))})
if a.worker is not None:
    import cv2
    pass
    from algorithms.preprocess.no_scan_preprocess import process_mpdat
    j=jobs[a.worker]
    if not resolve_runtime_path(j['output']).exists():
        source=str(resolve_runtime_path(j['source']))
        # The installed SDK file loader does not accept UTF-8 Chinese paths.
        # Keep an exact isolated ASCII-path copy and retain the original manifest path.
        if not source.isascii():
            alias=out/f'input_ascii_{a.worker}.mpdat'
            if not alias.exists():shutil.copyfile(source,alias)
            source=str(alias)
        gray,_,_,_=process_mpdat(source)
        ok,encoded=cv2.imencode('.png',gray)
        if not ok:raise RuntimeError('PNG encoding failed')
        resolve_runtime_path(j['output']).write_bytes(encoded.tobytes())
else:
    results=[]
    for i,j in enumerate(jobs):
        p=subprocess.run([sys.executable,'-m','scripts.calibration_validation.misc.preview_sl_source_groups','--inventory',str(a.inventory),'--worker',str(i)],cwd=ROOT,capture_output=True,text=True,errors='replace')
        results.append({**j,'returncode':p.returncode,'error':p.stderr[-1500:] if p.returncode else ''})
    (out/'manifest.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    print('groups',len(set(x['group'] for x in jobs)),'previews',len(jobs),'failed',sum(x['returncode']!=0 for x in results),flush=True)
