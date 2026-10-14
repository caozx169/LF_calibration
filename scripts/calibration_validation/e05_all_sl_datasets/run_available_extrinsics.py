"""Run the declared paired-objective protocol for ready SL/LF dataset entries."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from scripts.calibration_validation.common.compare_extrinsic_objectives import load_inputs
from scripts.calibration_validation.common.validate_pnp_sl_reference import dump


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--observations',type=Path,nargs='+',required=True)
    ap.add_argument('--output-name',default='extrinsic_final')
    args=ap.parse_args()
    statuses=[]
    for obs in args.observations:
        data=json.loads(obs.read_text(encoding='utf8'))
        for d in data['datasets']:
            dataset=d['dataset'];sl=args.root/dataset/'sl_native';out=args.root/dataset/args.output_name
            row=dict(dataset=dataset,observations=str(obs),sl_dir=str(sl),output=str(out))
            if not (sl/'summary.json').exists():
                row.update(status='unavailable',reason='no SL measurements');statuses.append(row);continue
            if 'detected_count' not in json.loads((sl/'summary.json').read_text()):
                row.update(status='pending',reason='SL measurements not finalized');statuses.append(row);continue
            try:
                dd,board,frames=load_inputs(obs,sl,dataset)
            except Exception as exc:
                row.update(status='input_error',reason=repr(exc));statuses.append(row);continue
            row.update(paired_frames=len(frames),input_LF_poses=len(d['poses']),excluded=dd['experiment_exclusions'])
            stored_only = len(frames)<8
            if len(frames)<3 or (stored_only and not d.get('hasVerifiedStoredIntrinsics',True)):
                row.update(status='insufficient_correspondences',reason='fewer than3 frames or unavailable stored K for small-sample T-only diagnostic');statuses.append(row);continue
            row['protocol'] = 'stored_K_only_diagnostic' if stored_only else 'train_K_and_T_holdout'
            if (out/'summary.json').exists():
                raise RuntimeError(f'Existing completed output {out}; choose a new --output-name. Inputs may have changed, so existing results are not silently reused.')
            elif out.exists() and any(out.iterdir()):
                row.update(status='previous_run_incomplete',reason='inspect log and use a new explicit output-name after repair')
            else:
                out.parent.mkdir(parents=True,exist_ok=True)
                log=out.parent/(args.output_name+'.log')
                cmd=[sys.executable,'-m', 'scripts.calibration_validation.common.compare_extrinsic_objectives',
                     '--observations',str(obs),'--sl-dir',str(sl),'--output',str(out),'--dataset',dataset]
                if stored_only: cmd.append('--stored-k-only')
                with log.open('w',encoding='utf8') as handle:
                    result=subprocess.run(cmd,cwd=Path(__file__).resolve().parents[3],stdout=handle,stderr=subprocess.STDOUT)
                row.update(status='complete' if result.returncode==0 else 'fit_failed',exit_code=result.returncode,log=str(log))
            statuses.append(row)
            dump(args.root/(args.output_name+'_status.json'),statuses)
            print(dataset,row['status'],len(frames),flush=True)
    dump(args.root/(args.output_name+'_status.json'),statuses)


if __name__=='__main__':main()
