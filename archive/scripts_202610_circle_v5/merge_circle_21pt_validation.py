"""Merge complete distance-group validation shards with explicit coverage checks."""
from pathlib import Path
import argparse,json
import numpy as np
from probe_circle_phase_average import metrics


def phase_comparison(runs):
    result={}
    for mode in ['native','mean4','mean16']:
        points=[p for r in runs for e in r['evaluations'][mode] for p in e['point_evaluations']]
        frames=[p for r in runs for e in r['evaluations'][mode] for p in e['frame_evaluations']]
        assert len(points)==21 and {r['point'] for r in points}==set(range(1,22))
        assert len(frames)==105 and len({(r['point'],r['repeat']) for r in frames})==105
        result[mode]=dict(point_metrics=metrics([r['error_m'] for r in points]),frame_metrics=metrics([r['error_m'] for r in frames]),
            point04_frame_metrics=metrics([r['error_m'] for r in frames if r['point']==4]),
            near_frame_metrics=metrics([r['error_m'] for r in frames if r['point'] in [3,4,5]]))
    return {'adapted':result}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['native','phase'],required=True)
    ap.add_argument('--parts',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--native-reference',type=Path);args=ap.parse_args()
    paths=sorted(args.parts.glob('*.json'));assert paths
    sources=[json.loads(p.read_text()) for p in paths];runs=[r for s in sources for r in s['runs']]
    key='fold' if args.kind=='native' else 'group'
    assert sorted(int(r[key]) for r in runs)==list(range(21)), 'Must have every fold exactly once'
    runs.sort(key=lambda r:int(r[key]));held_all=[]
    for r in runs:
        c=r['checkpoints'][-1] if args.kind=='native' else r['evaluations']['native'][0]
        train,held=c['train_points'],c['heldout_points']
        assert len(train)==20 and len(held)==1 and not set(train)&set(held) and set(train)|set(held)==set(range(1,22))
        held_all.extend(held)
        predictions=c['predictions'] if args.kind=='native' else r['predictions']
        assert len(predictions)==105 and len({(p['point'],p['repeat']) for p in predictions})==105
        if args.kind=='native':
            expected={f'{p:02d}_{rep:02d}' for p in train for rep in range(1,6)}
            assert set(r['training_frame_visits'])==expected and min(r['training_frame_visits'].values())>0
    assert sorted(held_all)==list(range(1,22))
    merged={k:v for k,v in sources[0].items() if k not in ['runs','active_run','comparison']}
    merged.update(runs=runs,merged_from=[str(p) for p in paths],coverage={'distance_groups':21,'heldout_frames':105})
    if args.kind=='native':
        core=['module','steps','lr','stride','roi','sequence','augment','spatial_augment','accumulate','seed','target','split']
        assert all(all(s['arguments'].get(k)==sources[0]['arguments'].get(k) for k in core) for s in sources)
        merged['arguments']=dict(sources[0]['arguments'],folds=list(range(21)),out=str(args.out))
    else:
        assert all(s['offsets_xy']==sources[0]['offsets_xy'] and s['step']==1360 for s in sources)
        merged['execution_backends']=[dict(gpu=g,torch=t,batch=b) for g,t,b in sorted({(s['gpu'],s['torch'],s['batch']) for s in sources})]
        merged['completed_serially_groups']=[int(r['group']) for s in sources if s['batch']==1 for r in s['runs']]
        merged['serial_execution_note']='Fold 3 failed the full-map batch parity tolerance; folds 3 and 4 were completed with batch size 1. No tolerance was relaxed.'
        for k in ['gpu','torch','batch','weights','fold_results','standalone_runtime']:merged.pop(k,None)
        reference=json.loads(args.native_reference.read_text());ref={r['fold']:r for r in reference['runs']}
        diffs=[]
        for r in runs:
            expected={(p['point'],p['repeat']):p['D'] for p in ref[int(r['group'])]['checkpoints'][-1]['predictions']}
            diffs.extend(abs(p['native']-expected[(p['point'],p['repeat'])]) for p in r['predictions'])
        merged['max_native_disparity_parity_error_px']=float(max(diffs))
        assert max(diffs)<2e-5
        merged['comparison']=phase_comparison(runs)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(merged,indent=2,allow_nan=False),encoding='utf-8')
    print('MERGED',args.kind,len(runs),merged['coverage'])
    if args.kind=='phase':
        print('NATIVE_PARITY_PX',merged['max_native_disparity_parity_error_px'])
        for mode,r in merged['comparison']['adapted'].items():
            print(mode,'point',r['point_metrics'],'frame RMSE',r['frame_metrics']['rmse_m'],
                  'p04 max',r['point04_frame_metrics']['max_abs_m'],'near max',r['near_frame_metrics']['max_abs_m'])


if __name__=='__main__':main()
