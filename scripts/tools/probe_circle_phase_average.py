"""Evaluate fixed 4/16-position averages with training-only depth calibration.

Integer translations change the network sampling phase, not scene disparity.
Every prediction uses the translated target ROI. We average disparities before
converting to range. No position is selected using its depth error.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse,json,sys,time
import numpy as np

PHASES=[(x,y) for x in range(4) for y in range(4)]
DIAGONAL=[i for i,(x,y) in enumerate(PHASES) if x==y]


def predict_phases(model,stack,circle,batch_size=2,check_batch=False,phase_offsets=None):
    import torch
    import torch.nn.functional as F
    assert stack.shape==(9,512,512) and stack.dtype==np.float32
    cx,cy,rad=circle
    x=torch.from_numpy(stack)[None,:,None].repeat(1,1,3,1,1).cuda()
    padded=F.pad(x.view(1,27,512,512),(3,0,3,0),mode='reflect')
    yy,xx=torch.meshgrid(torch.arange(512,device=x.device),torch.arange(512,device=x.device),indexing='ij')
    phase_offsets=PHASES if phase_offsets is None else phase_offsets
    assert phase_offsets and all(0<=dx<4 and 0<=dy<4 for dx,dy in phase_offsets)
    values=[];parity=None
    with torch.inference_mode():
        for start in range(0,len(phase_offsets),batch_size):
            offsets=phase_offsets[start:start+batch_size]
            patches=[padded[:,:,3-dy:515-dy,3-dx:515-dx].reshape(1,9,3,512,512) for dx,dy in offsets]
            batch=torch.cat(patches,0)
            pred=model(batch)['disp'][:,0]
            assert torch.isfinite(pred).all()
            for i,(dx,dy) in enumerate(offsets):
                mask=(xx-cx-dx)**2+(yy-cy-dy)**2<(.6*rad)**2
                values.append(float(pred[i][mask].mean()))
                if check_batch and start==0:
                    single=model(batch[i:i+1])['disp'][0,0]
                    check=dict(batch_index=i,roi_mean_abs_delta=float(abs(single[mask].mean()-pred[i][mask].mean())),
                               full_map_max_abs_delta=float((single-pred[i]).abs().max()))
                    assert check['roi_mean_abs_delta']<2e-5 and check['full_map_max_abs_delta']<2e-4,check
                    if parity is None:parity=[]
                    parity.append(check)
    return values,parity


def fit(z,d):return np.linalg.lstsq(np.c_[1/np.asarray(z),np.ones(len(z))],d,rcond=None)[0]


def metrics(e):
    e=np.asarray(e)
    if len(e)==0:return dict(n=0,rmse_m=None,mae_m=None,max_abs_m=None,within_02_fraction=None)
    return dict(n=len(e),rmse_m=float(np.sqrt(np.mean(e**2))),mae_m=float(np.mean(abs(e))),
                max_abs_m=float(max(abs(e))),within_02_fraction=float(np.mean(abs(e)<=.2)))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--inputs',type=Path,required=True);ap.add_argument('--weights',type=Path,required=True)
    ap.add_argument('--fold-results',type=Path,required=True);ap.add_argument('--final',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--batch',type=int,default=2)
    ap.add_argument('--step',type=int,default=960)
    ap.add_argument('--standalone-runtime',action='store_true')
    ap.add_argument('--groups',nargs='+',default=['baseline','0','1','2','final'])
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    import torch
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    asset=args.repo/'assets/models/lfdisp_v5_20260526_2'
    if args.standalone_runtime:
        sys.path.insert(0,str(args.repo/'assets/models/lfdisp_v6_pretrain_version_4/runtime_src'))
        from omegaconf import OmegaConf
        from hydra.utils import instantiate
        cfg=OmegaConf.load(asset/'hparams.yaml');cfg.model.vit_ckpt=str(asset/'da_ckpts')
        model=instantiate(cfg.model)
        ckpt=torch.load(asset/'last.ckpt',map_location='cpu',weights_only=False)
        model.load_state_dict({k.removeprefix('model.'):v for k,v in ckpt['state_dict'].items() if k.startswith('model.')},strict=True)
    else:
        sys.path.insert(0,str(args.repo/'src'))
        from lfdisp.lf.depth_models.lfdisp_v5 import LFDispV5Runtime
        rt=LFDispV5Runtime();model,cfg=rt.load_model(SimpleNamespace(config_path=asset/'hparams.yaml',ckpt_path=asset/'last.ckpt',
            da_ckpt_dir=asset/'da_ckpts',use_visibility='config',gru_iters=None))
    initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model=model.eval().cuda()
    rows=json.loads((args.inputs/'results.json').read_text())['rows']
    rows=sorted([r for r in rows if r['stride']==1 and r['mode']=='selected_step'],key=lambda r:(r['point'],r['repeat']))
    assert len(rows)==105
    z={p:next(r['Z_m'] for r in rows if r['point']==p) for p in range(1,22)}
    points=sorted(z,key=z.get)
    fold_source=json.loads(args.fold_results.read_text())
    fold_specs={r['fold']:next(c for c in r['checkpoints'] if c['step']==args.step) for r in fold_source['runs']}
    for spec in fold_specs.values():
        assert not set(spec['train_points'])&set(spec['heldout_points'])
        assert set(spec['train_points'])|set(spec['heldout_points'])==set(points)
    final_source=json.loads((args.final/'results.json').read_text())
    result=dict(model=cfg.name,torch=torch.__version__,gpu=torch.cuda.get_device_name(),batch=args.batch,step=args.step,
        weights=str(args.weights),fold_results=str(args.fold_results),final_candidate=str(args.final),standalone_runtime=args.standalone_runtime,
        offsets_xy=PHASES,diagonal_indices=DIAGONAL,roi_radius_fraction=.6,
        padding='Integer translation using torch reflect padding at the image edges',
        aggregation='Arithmetic mean of the specified phase ROI disparity means; then depth conversion',
        protocol='Every model evaluated on all105 frames. Holdout definitions come from the saved training results; '
                 'all depth fits use that fold training groups only. Final checkpoint uses all21 points; its errors are training-fit residuals.',runs=[])
    for group in args.groups:
        model.load_state_dict(initial,strict=True);model.eval()
        if group=='baseline':
            expected={(r['point'],r['repeat']):r['stats_sensor_step']['inner60']['mean'] for r in rows}
        elif group=='final':
            ckpt=torch.load(args.final/'last.ckpt',map_location='cpu',weights_only=False)
            model.load_state_dict({k.removeprefix('model.'):v for k,v in ckpt['state_dict'].items() if k.startswith('model.')},strict=True)
            expected={(r['point'],r['repeat']):r['D'] for r in final_source['runs'][0]['checkpoints'][-1]['predictions']}
        else:
            fold=int(group);ckpt=torch.load(args.weights/f'fold{fold}_step{args.step}.pt',map_location='cpu',weights_only=False)
            _,unexpected=model.load_state_dict(ckpt['changed_state_dict'],strict=False);assert not unexpected
            saved=fold_specs[fold]
            expected={(r['point'],r['repeat']):r['D'] for r in saved['predictions']}
        records=[];parity=None;start=time.perf_counter()
        for idx,r in enumerate(rows):
            key=(r['point'],r['repeat']);stack=np.load(args.inputs/f'inputs/stride1/{key[0]:02d}_{key[1]:02d}.npy')
            t=time.perf_counter();values,check=predict_phases(model,stack,r['circle_crop_xy_radius'],args.batch,idx==0)
            assert abs(values[0]-expected[key])<2e-5,(group,key,values[0],expected[key])
            if check:parity=check
            records.append(dict(point=key[0],repeat=key[1],Z_m=r['Z_m'],native=values[0],
                mean4=float(np.mean(np.array(values)[DIAGONAL])),mean16=float(np.mean(values)),phase_D=values,
                seconds=time.perf_counter()-t))
            if idx==0 or key[1]==5:
                print('INFER',group,key,'seconds',round(time.perf_counter()-start,1),
                      'memGB',round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
        record=dict(group=group,predictions=records,batch_parity=parity,seconds=time.perf_counter()-start,evaluations={})
        for statistic in ['native','mean4','mean16']:
            d={p:float(np.median([r[statistic] for r in records if r['point']==p])) for p in points}
            # Baseline receives the exact same three distance folds. Final is fit-only.
            fold_ids=sorted(fold_specs) if group=='baseline' else ([-1] if group=='final' else [int(group)])
            evals=[]
            for fold in fold_ids:
                held=[] if fold==-1 else fold_specs[fold]['heldout_points']
                train=points if fold==-1 else fold_specs[fold]['train_points'];a,c=fit([z[p] for p in train],[d[p] for p in train])
                targets=points if fold==-1 else held
                frame_rows=[]
                for r in records:
                    if r['point'] in targets:
                        zz=a/(r[statistic]-c);frame_rows.append(dict(point=r['point'],repeat=r['repeat'],Z_m=r['Z_m'],
                                                          prediction_m=float(zz),error_m=float(zz-r['Z_m'])))
                point_rows=[dict(point=p,Z_m=z[p],prediction_m=float(a/(d[p]-c)),error_m=float(a/(d[p]-c)-z[p])) for p in targets]
                evals.append(dict(fold=fold,train_points=train,heldout_points=held,A=float(a),C=float(c),
                                  point_evaluations=point_rows,frame_evaluations=frame_rows))
            record['evaluations'][statistic]=evals
        result['runs'].append(record)
        (args.out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
        print('DONE_GROUP',group,round(record['seconds'],1),'batch parity',parity,flush=True)
    result['comparison']={}
    for category in ['baseline','adapted','final']:
        selected=[r for r in result['runs'] if (r['group']==category if category in ['baseline','final'] else r['group'].isdigit())]
        if not selected:continue
        summary={}
        for statistic in ['native','mean4','mean16']:
            pts=[p for r in selected for e in r['evaluations'][statistic] for p in e['point_evaluations']]
            frames=[p for r in selected for e in r['evaluations'][statistic] for p in e['frame_evaluations']]
            summary[statistic]=dict(point_metrics=metrics([r['error_m'] for r in pts]),frame_metrics=metrics([r['error_m'] for r in frames]),
                point04_frame_metrics=metrics([r['error_m'] for r in frames if r['point']==4]),
                near_frame_metrics=metrics([r['error_m'] for r in frames if r['point'] in [3,4,5]]))
        result['comparison'][category]=summary
    (args.out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print('COMPLETE',json.dumps(result['comparison']),flush=True)


if __name__=='__main__':main()
