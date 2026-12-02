"""Bounded known-cache discovery and auto-pattern SL geometry measurement."""

from configs.contracts import resolve_runtime_path

from configs.contracts import RUNS_ROOT
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = RUNS_ROOT / 'calibration/20260930_all_sl'
MATLAB = 'C:/Program Files/MATLAB/R2024a/bin/matlab.exe'


def main():
    jobs = []
    for dataset in sorted(Path('D:/BBNC/Dataset').glob('20*')):
        if not dataset.is_dir():
            continue
        for relative in ['depth_cache', 'depth', 'raw/depth', 'noscan3/depth_cache', '.']:
            base = dataset/relative
            if not base.is_dir():
                continue
            sets = []
            for s in sorted(base.iterdir()):
                # Include board candidates, but not pointboard/characterboard.
                if not s.is_dir() or not ('check' in s.name.lower() or s.name.lower() in ['board','board2','calib']):
                    continue
                images = sorted(s.glob('*.png'))
                if images and any((p.with_name(p.stem+'_x.tif')).exists() for p in images):
                    sets.append(s.name)
            if not sets:
                continue
            label = dataset.name
            if any(j['dataset']==label for j in jobs):
                label += '_'+relative.replace('/','_')
            output = OUT/label/'sl_native'
            output.mkdir(parents=True, exist_ok=True)
            samples = [{'key':name+'/'+p.stem,'gray_path':str(p),'detected':False}
                       for name in sets for p in sorted((base/name).glob('*.png'))]
            # No image values inspected here, all candidates become denominator.
            manifest = output/'summary.json'
            if not manifest.exists():
                manifest.write_text(json.dumps({'samples':samples}),encoding='utf-8')
            jobs.append({'dataset':label,'cache_root':str(base),'sets':sets,'output':str(output),'candidates':len(samples)})
    extra = [(p.name, p, [s.name for s in p.iterdir() if s.is_dir() and list(s.glob('*.png'))])
             for p in sorted((OUT/'decoded_cache').glob('*')) if p.is_dir()]
    extra += [('20240925',Path('D:/BBNC/Dataset/20240925'),['.']),
              ('legacy_tmp',Path('D:/BBNC/Dataset/tmp/raw/depth'),['checkboard']),
              ('20241120',Path('D:/BBNC/Dataset/20241120'),['checkboard']),
              ('20241013_real',Path('D:/BBNC/Dataset/20241013/raw/depth'),['real']),
              ('20241202_real',Path('D:/BBNC/Dataset/20241202/depth'),['real'])]
    for label, base, sets in extra:
        if not sets or any(j['dataset']==label for j in jobs):
            continue
        samples = [{'key':(base/name).name+'/'+p.stem,'gray_path':str(p),'detected':False}
                   for name in sets for p in sorted((base/name).glob('*.png'))]
        if not samples:
            continue
        output = OUT/label/'sl_native'
        output.mkdir(parents=True,exist_ok=True)
        if not (output/'summary.json').exists():
            (output/'summary.json').write_text(json.dumps({'samples':samples}),encoding='utf-8')
        jobs.append({'dataset':label,'cache_root':str(base),'sets':sets,'output':str(output),'candidates':len(samples)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'cache_jobs.json').write_text(json.dumps(jobs,indent=2),encoding='utf-8')
    for job in jobs:
        output = Path(resolve_runtime_path(job['output']))
        prior = json.loads((output/'summary.json').read_text(encoding='utf-8'))
        if 'detected_count' in prior and prior.get('attempted') == job['candidates']:
            print('SKIP completed '+job['dataset'],flush=True)
            continue
        print('BEGIN '+json.dumps(job),flush=True)
        command = "addpath('"+str(ROOT/"scripts/calibration_validation/e02_reference_checks").replace('\\','/')+"'); export_sl_corner_fallback('"+str(output).replace('\\','/')+"');"
        with (output/'matlab_detector.log').open('w',encoding='utf-8') as log:
            r = subprocess.run([MATLAB,'-batch',command],stdout=log,stderr=subprocess.STDOUT)
        if r.returncode:
            print('MATLAB FAILED '+job['dataset'],flush=True)
        cmd = [sys.executable,'-m', 'scripts.calibration_validation.common.check_sl_native_geometry',
               '--cache-root',job['cache_root'],'--output',job['output'],'--sets',*job['sets'],'--matlab-first']
        with (output/'measure.log').open('w',encoding='utf-8') as log:
            r = subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        print('DONE '+job['dataset']+' exit='+str(r.returncode),flush=True)


if __name__=='__main__':
    main()
