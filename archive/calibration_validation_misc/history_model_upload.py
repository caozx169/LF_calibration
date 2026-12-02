"""E30 upload complete repacked datasets while the GPU consumes earlier ones.

The complete original manifest is available before starting, but a remote
dataset readiness marker is written only AFTER SCP exits zero and every file
size/NPZ header is verified. No partial file is exposed to the model worker.
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import scripts.calibration_validation.common.history_model_batch as M

REMOTE='/home/disk2/calibration_history_20261009/inputs'
CHECKER='/home/disk1/LFdisp/data/experiments/calibration_history_20261009/history_model_upload_ready_remote.py'
PYTHON='/home/caozx/miniconda3/envs/LFdisp/bin/python'


def run(args):
    subprocess.run(args,check=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=M.OUT);ap.add_argument('--skip-upload',nargs='*',default=[])
    args=ap.parse_args();os.chdir(M.ROOT);root=args.root.resolve();src=root/'transfer_inputs'
    manifest=json.loads((root/'inputs/manifest.json').read_text(encoding='utf-8'));assert len(manifest['entries'])==434
    metadata=root/'upload_manifests';metadata.mkdir(exist_ok=True)
    run(['ssh','-T','A1003',f'mkdir -p {REMOTE}/_transfer_manifests {REMOTE}/_ready'])
    run(['scp',(root/'inputs/manifest.json').relative_to(M.ROOT).as_posix(),f'A1003:{REMOTE}/manifest.json'])
    names=list(dict.fromkeys(e['dataset'] for e in manifest['entries']));progress=[]
    for ds in names:
        group=[e for e in manifest['entries'] if e['dataset']==ds]
        print('upload waiting for lossless pack',ds,len(group),flush=True)
        while not all((src/e['input_npz']).is_file() for e in group):time.sleep(2)
        start=time.time()
        packed=[dict(input_npz=e['input_npz'],bytes=(src/e['input_npz']).stat().st_size) for e in group]
        mf=metadata/(ds+'.json');M.dump(mf,dict(dataset=ds,entries=packed))
        if ds not in args.skip_upload:
            run(['scp','-r',(src/ds).relative_to(M.ROOT).as_posix(),f'A1003:{REMOTE}/'])
        run(['scp',mf.relative_to(M.ROOT).as_posix(),f'A1003:{REMOTE}/_transfer_manifests/{ds}.json'])
        run(['ssh','-T','A1003',f'{PYTHON} {CHECKER} --root {REMOTE} --manifest {REMOTE}/_transfer_manifests/{ds}.json'])
        progress.append(dict(dataset=ds,n=len(group),bytes=sum(e['bytes'] for e in packed),seconds=time.time()-start,status='uploaded_verified_ready'))
        M.dump(root/'upload_progress.json',progress)
        print('upload dataset complete',ds,progress[-1],flush=True)
    while not (src/'manifest.json').is_file():time.sleep(2)
    run(['scp',(src/'manifest.json').relative_to(M.ROOT).as_posix(),f'A1003:{REMOTE}/manifest.json'])
    M.dump(root/'upload_completion.json',progress)
    print('ALL DATASETS UPLOADED AND SIZE/HEADER VERIFIED',flush=True)


if __name__=='__main__':main()
