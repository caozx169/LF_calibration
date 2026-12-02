"""Observe/stop only this E30 worker, only at a completed-dataset wait boundary."""
import argparse
import collections
import json
import os
import signal
from pathlib import Path


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stop-at-boundary',action='store_true');args=ap.parse_args()
    source=Path('/home/disk2/calibration_history_20261009/inputs')
    output=Path('/home/disk1/LFdisp/data/experiments/calibration_history_20261009/predictions')
    manifest=json.loads((source/'manifest.json').read_text());want=collections.Counter(e['dataset'] for e in manifest['entries'])
    records=json.loads((output/'progress.json').read_text());done=collections.Counter(r['dataset'] for r in records)
    order=list(dict.fromkeys(e['dataset'] for e in manifest['entries']))
    waiting=next((ds for ds in order if done[ds]<want[ds]),None)
    safe=waiting is not None and not (source/'_ready'/(waiting+'.json')).exists()
    matches=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:cmd=(p/'cmdline').read_bytes().decode().strip('\0').split('\0')
        except (OSError,UnicodeDecodeError):continue
        if not any(a.endswith('/history_model_inference_remote.py') for a in cmd):continue
        if '--out' in cmd and cmd[cmd.index('--out')+1]==str(output) and '--wait-ready' in cmd:
            matches.append(int(p.name))
    result=dict(own_worker_pids=matches,done_by_dataset=dict(done),waiting_dataset=waiting,safe_completed_dataset_boundary=safe)
    print(json.dumps(result,indent=2),flush=True)
    if args.stop_at_boundary:
        assert safe and len(matches)==1,'Refuse to stop outside an identified own-worker completed-dataset wait boundary'
        os.kill(matches[0],signal.SIGINT)
        print('SIGINT sent only to own E30 worker',matches[0],flush=True)


if __name__=='__main__':main()
