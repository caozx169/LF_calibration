"""Re-fit every calibration using training distances only for each saved fold."""
from pathlib import Path
import argparse,json
import numpy as np
from explore_circle_21pt_calibration import predictor, metrics


def summarize(data, name):
    runs=data['runs']; out=[]
    if not runs or any(r['fold']==-1 for r in runs):return out
    steps=sorted(set.intersection(*[set(c['step'] for c in r['checkpoints']) for r in runs]))
    for step in steps:
        for kind in ['inverse2','invz_poly2','isotonic_pchip']:
            evaluations=[]; frame_evaluations=[]
            for run in runs:
                c=next(c for c in run['checkpoints'] if c['step']==step)
                train,held=c['train_points'],c['heldout_points']
                z={e['point']:e['Z_m'] for e in c['evaluation']}
                d={p:float(np.median([r['D'] for r in c['predictions'] if r['point']==p])) for p in z}
                f=predictor(np.array([d[p] for p in train]),np.array([z[p] for p in train]),kind)
                for p in held:
                    prediction=float(f(np.array([[d[p]]]))[0])
                    extrapolated=d[p]<min(d[t] for t in train) or d[p]>max(d[t] for t in train)
                    evaluations.append(dict(point=p,Z_m=z[p],prediction_m=prediction,error_m=prediction-z[p],
                                            extrapolated=extrapolated,D=d[p]))
                    for row in c['predictions']:
                        if row['point']!=p:continue
                        pred=float(f(np.array([[row['D']]]))[0])
                        frame_evaluations.append(dict(point=p,repeat=row['repeat'],Z_m=z[p],prediction_m=pred,error_m=pred-z[p]))
            if len({r['point'] for r in evaluations})!=len(evaluations):
                raise ValueError('Repeated held-out points cannot count as independent distance samples')
            record=dict(name=name,step=step,calibration=kind,point_metrics=metrics([r['error_m'] for r in evaluations]),
                        internal_point_metrics=metrics([r['error_m'] for r in evaluations if not r['extrapolated']]),
                        frame_metrics=metrics([r['error_m'] for r in frame_evaluations]),
                        evaluations=evaluations,frame_evaluations=frame_evaluations)
            near=[r['error_m'] for r in frame_evaluations if r['point'] in [3,4,5]]
            if near:record['nearby_three_points_frame_metrics']=metrics(near)
            p4=[r['error_m'] for r in frame_evaluations if r['point']==4]
            if p4:record['point04_frame_metrics']=metrics(p4)
            out.append(record)
    return out


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);args=ap.parse_args()
    result=[]
    for path in sorted(args.root.glob('*.json')):
        data=json.loads(path.read_text())
        if isinstance(data,dict) and 'runs' in data and data['runs'] and all('fold' in r and 'checkpoints' in r for r in data['runs']):
            result.extend(summarize(data,path.stem))
    (args.root/'training_comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    for r in sorted([r for r in result if r['calibration']=='inverse2'],key=lambda r:r['point_metrics']['rmse_m']):
        print(r['name'],r['step'],r['point_metrics'],'p4',r.get('point04_frame_metrics'),flush=True)


if __name__=='__main__':main()
