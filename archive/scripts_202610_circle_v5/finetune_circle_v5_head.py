"""Bounded scalar-range fine-tuning trial with complete distance-group holdout.

Only the existing disparity-update head is trainable. Laser labels supervise
the target ROI mean; they are not fabricated dense scene-depth labels.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse,json,sys,time
import numpy as np


def coefficients(z,d):
    return np.linalg.lstsq(np.c_[1/np.asarray(z),np.ones(len(z))],d,rcond=None)[0]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--inputs',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--steps',type=int,default=80);ap.add_argument('--lr',type=float,default=1e-5)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(args.repo/'src'))
    import torch
    import torch.nn.functional as F
    from lfdisp.lf.depth_models.lfdisp_v5 import LFDispV5Runtime
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    asset=args.repo/'assets/models/lfdisp_v5_20260526_2';rt=LFDispV5Runtime()
    model,cfg=rt.load_model(SimpleNamespace(config_path=asset/'hparams.yaml',ckpt_path=asset/'last.ckpt',
            da_ckpt_dir=asset/'da_ckpts',use_visibility='config',gru_iters=None))
    model=model.eval().cuda()
    for p in model.parameters():p.requires_grad_(False)
    head=model.update_block.disp_head
    for p in head.parameters():p.requires_grad_(True)
    initial={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
    source=json.loads((args.inputs/'results.json').read_text())
    rows=sorted([r for r in source['rows'] if r['stride']==1 and r['mode']=='selected_step'],key=lambda r:(r['point'],r['repeat']))
    assert len(rows)==105
    points=sorted({r['point'] for r in rows},key=lambda p:next(r['Z_m'] for r in rows if r['point']==p))
    z={p:next(r['Z_m'] for r in rows if r['point']==p) for p in points}
    before={p:float(np.median([r['stats_sensor_step']['inner60']['mean'] for r in rows if r['point']==p])) for p in points}
    # Cache source FP32 arrays in CPU RAM. Crops are the same 512x512 inputs as baseline.
    arrays={};masks={};yy,xx=np.indices((512,512))
    for r in rows:
        key=(r['point'],r['repeat']);arrays[key]=np.load(args.inputs/f'inputs/stride1/{key[0]:02d}_{key[1]:02d}.npy')
        cx,cy,rad=r['circle_crop_xy_radius'];mask=(xx-cx)**2+(yy-cy)**2<(.6*rad)**2
        masks[key]=torch.from_numpy(mask).cuda()
    result=dict(checkpoint=str(asset/'last.ckpt'),model_name=cfg.name,steps=args.steps,lr=args.lr,
        trainable_module='update_block.disp_head',trainable_parameters=sum(p.numel() for p in head.parameters()),
        folds=3,split='Sort 21 distance groups by range; fold=rank modulo 3; all five frames of held-out distances excluded',
        supervision='One target ROI mean per frame from laser range through baseline A/Z+C fitted ONLY on training distances',
        loss='smooth_l1((ROI_mean - (A_train/Z+C_train))*Z^2/A_train, 0, beta=0.1m); head weights only, fixed 80 steps',
        precision='FP32, TF32 disabled; model eval mode; no augmentation, no validation-based early stopping',runs=[])

    def tensor(key):return torch.from_numpy(arrays[key])[None,:,None].repeat(1,1,3,1,1).cuda()
    for fold in range(3):
        head.load_state_dict(initial);head.eval();torch.manual_seed(20261019+fold)
        rng=np.random.default_rng(20261019+fold)
        held=points[fold::3];train=[p for p in points if p not in held]
        a,c=coefficients([z[p] for p in train],[before[p] for p in train])
        assert not set(train)&set(held) and len(train)==14 and len(held)==7
        # Confirm the local gradient-enabled model starts from the unchanged baseline.
        key=(held[0],1)
        with torch.no_grad():mu=float(model(tensor(key))['disp'][0,0][masks[key]].mean())
        expected=next(r['stats_sensor_step']['inner60']['mean'] for r in rows if (r['point'],r['repeat'])==key)
        assert abs(mu-expected)<2e-6,(mu,expected)
        optimizer=torch.optim.AdamW(head.parameters(),lr=args.lr,weight_decay=0.)
        losses=[];start=time.perf_counter();order=[]
        for step in range(args.steps):
            if not order:order=rng.permutation(train).tolist()
            p=order.pop();rep=int(rng.integers(1,6));key=(p,rep)
            optimizer.zero_grad(set_to_none=True)
            prediction=model(tensor(key))['disp'][0,0]
            mean=prediction[masks[key]].mean();target=float(a/z[p]+c)
            err=(mean-target)*(z[p]**2/a)
            loss=F.smooth_l1_loss(err,torch.zeros_like(err),beta=.1)
            assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
            optimizer.step();losses.append(float(loss.detach()))
            if (step+1)%20==0:print(f'fold {fold} step {step+1}/{args.steps} loss {np.mean(losses[-20:]):.6f}',flush=True)
        predictions=[]
        with torch.inference_mode():
            for r in rows:
                key=(r['point'],r['repeat']);disp=model(tensor(key))['disp'][0,0]
                assert torch.isfinite(disp).all()
                predictions.append(dict(point=key[0],repeat=key[1],D=float(disp[masks[key]].mean())))
        after={p:float(np.median([r['D'] for r in predictions if r['point']==p])) for p in points}
        aa,cc=coefficients([z[p] for p in train],[after[p] for p in train])
        evaluation=[dict(point=p,Z_m=z[p],D_before=before[p],D_after=after[p],
            baseline_prediction_m=float(a/(before[p]-c)),fine_tuned_prediction_m=float(aa/(after[p]-cc))) for p in held]
        record=dict(fold=fold,train_points=train,heldout_points=held,baseline_coefficients=[float(a),float(c)],
            fine_tuned_coefficients=[float(aa),float(cc)],losses=losses,evaluation=evaluation,
            predictions=predictions,seconds=time.perf_counter()-start,
            head_delta_l2=float(np.sqrt(sum(float(torch.sum((v.detach().cpu()-initial[k])**2)) for k,v in head.state_dict().items()))))
        result['runs'].append(record)
        torch.save(dict(head_state_dict={k:v.detach().cpu() for k,v in head.state_dict().items()},
                        source_checkpoint=str(asset/'last.ckpt'),training=record),args.out/f'fold{fold}_head.pt')
        (args.out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
        print('FOLD_DONE',fold,[(x['point'],round(x['fine_tuned_prediction_m']-x['Z_m'],3)) for x in evaluation],flush=True)
    evaluations=[e for r in result['runs'] for e in r['evaluation']]
    assert len(evaluations)==21 and len({e['point'] for e in evaluations})==21
    for name,column in [('baseline','baseline_prediction_m'),('fine_tuned','fine_tuned_prediction_m')]:
        err=np.array([x[column]-x['Z_m'] for x in evaluations])
        result[name+'_metrics']=dict(rmse_m=float(np.sqrt(np.mean(err**2))),mae_m=float(np.mean(abs(err))),max_abs_m=float(max(abs(err))))
    (args.out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print('COMPLETE',result['baseline_metrics'],result['fine_tuned_metrics'],flush=True)


if __name__=='__main__':main()
