"""Counterfactual geometry response, not additional physical accuracy data."""
from pathlib import Path
import argparse,json,sys
import numpy as np


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--inputs',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--weights',type=Path);ap.add_argument('--step',type=int,default=480)
    ap.add_argument('--stride',type=int,default=1);ap.add_argument('--repeats',type=int,nargs='+',default=[1,2,3,4,5])
    ap.add_argument('--points',type=int,nargs='+')
    ap.add_argument('--modes',nargs='+',choices=['native','duplicate_center','shift_minus','shift_plus','scale09','scale11','despot',
                    'translate_x1','translate_x2','translate_y1','translate_y2']+[f'phase{x}{y}' for x in range(4) for y in range(4)],
                    default=['native','duplicate_center','shift_minus','shift_plus','scale09','scale11'])
    ap.add_argument('--final-checkpoint',type=Path)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    import torch
    import torch.nn.functional as F
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    asset=args.repo/'assets/models/lfdisp_v5_20260526_2'
    sys.path.insert(0,str(args.repo/'assets/models/lfdisp_v6_pretrain_version_4/runtime_src'))
    cfg=OmegaConf.load(asset/'hparams.yaml');cfg.model.vit_ckpt=str(asset/'da_ckpts')
    model=instantiate(cfg.model).eval().cuda()
    base=torch.load(asset/'last.ckpt',map_location='cpu',weights_only=False)
    initial={k.removeprefix('model.'):v for k,v in base['state_dict'].items() if k.startswith('model.')}
    if args.final_checkpoint:
        final=torch.load(args.final_checkpoint,map_location='cpu',weights_only=False)
        initial={k.removeprefix('model.'):v for k,v in final['state_dict'].items() if k.startswith('model.')}
    rows=json.loads((args.inputs/'results.json').read_text())['rows']
    rows=[r for r in rows if r['stride']==args.stride and r['mode']=='selected_step' and r['repeat'] in args.repeats]
    points=sorted({r['point'] for r in rows},key=lambda p:next(r['Z_m'] for r in rows if r['point']==p))
    # Preserve the full distance-order fold definition even when probing a subset.
    if args.points:rows=[r for r in rows if r['point'] in args.points]
    yy,xx=np.indices((512,512));result=[]
    for fold in ([-1] if args.weights is None else [0,1,2]):
        model.load_state_dict(initial,strict=True)
        if args.weights:
            ckpt=torch.load(args.weights/f'fold{fold}_step{args.step}.pt',map_location='cpu',weights_only=False)
            missing,unexpected=model.load_state_dict(ckpt['changed_state_dict'],strict=False)
            assert not unexpected
            held=ckpt['arguments'].get('held_points') or points[fold::3]
        else: held=points
        with torch.inference_mode():
            for r in rows:
                if r['point'] not in held:continue
                p,rep=r['point'],r['repeat'];cx,cy,rad=r['circle_crop_xy_radius']
                stack=np.load(args.inputs/f'inputs/stride{args.stride}/{p:02d}_{rep:02d}.npy')
                x=torch.from_numpy(stack)[None,:,None].repeat(1,1,3,1,1).cuda()
                for mode in args.modes:
                    changed=x;factor=1.;ccx,ccy,rr=cx,cy,rad;cleaned=0
                    if mode=='duplicate_center':changed=x[:,4:5].repeat(1,9,1,1,1)
                    elif mode=='despot':
                        import cv2
                        fixed=stack.copy();roi=(xx-cx)**2+(yy-cy)**2<(.8*rad)**2
                        for v in range(9):
                            median=cv2.medianBlur(stack[v],5)
                            hot=(stack[v]-median>.15)&(median<.3)&roi
                            fixed[v][hot]=median[hot];cleaned+=int(hot.sum())
                        changed=torch.from_numpy(fixed)[None,:,None].repeat(1,1,3,1,1).cuda()
                    elif mode.startswith('shift_'):
                        delta=.03 if mode=='shift_plus' else -.03
                        theta=torch.eye(2,3,device=x.device)[None].repeat(9,1,1)
                        offsets=model.viewspos.to(x.device)
                        theta[:,0,2]=2*delta*args.stride*offsets[:,1]/512
                        theta[:,1,2]=2*delta*args.stride*offsets[:,0]/512
                        grid=F.affine_grid(theta,(9,3,512,512),align_corners=False)
                        changed=F.grid_sample(x[0],grid,padding_mode='reflection',align_corners=False)[None]
                    elif mode.startswith('scale'):
                        factor=.9 if mode=='scale09' else 1.1
                        theta=torch.eye(2,3,device=x.device)[None];theta[:,:,:2]/=factor
                        grid=F.affine_grid(theta,(1,27,512,512),align_corners=False)
                        changed=F.grid_sample(x.view(1,27,512,512),grid,padding_mode='reflection',align_corners=False).view(1,9,3,512,512)
                        ccx=(cx-255.5)*factor+255.5;ccy=(cy-255.5)*factor+255.5;rr=rad*factor
                    elif mode.startswith('translate_') or mode.startswith('phase'):
                        if mode.startswith('phase'):dx,dy=int(mode[5]),int(mode[6])
                        else:dx=int(mode[-1]) if '_x' in mode else 0;dy=int(mode[-1]) if '_y' in mode else 0
                        theta=torch.eye(2,3,device=x.device)[None];theta[:,0,2]=-2*dx/512;theta[:,1,2]=-2*dy/512
                        grid=F.affine_grid(theta,(1,27,512,512),align_corners=False)
                        changed=F.grid_sample(x.view(1,27,512,512),grid,padding_mode='reflection',align_corners=False).view(1,9,3,512,512)
                        ccx=cx+dx;ccy=cy+dy
                    mask=torch.from_numpy((xx-ccx)**2+(yy-ccy)**2<(.6*rr)**2).cuda()
                    disp=model(changed)['disp'][0,0]/(args.stride*factor)
                    result.append(dict(point=p,repeat=rep,fold=fold,mode=mode,D=float(disp[mask].mean()),Z_m=r['Z_m'],cleaned_pixels=cleaned))
        print('DONE_FOLD',fold,flush=True)
    report=dict(weights=str(args.weights),final_checkpoint=str(args.final_checkpoint),step=args.step,stride=args.stride,rows=result,
                protocol='Counterfactual: angular center duplication, +/-0.03 sensor-step disparity shifts, '
                         'uniform spatial scales 0.9/1.1 with disparity units corrected, integer spatial translations; not physical new-distance validation.')
    (args.out/'response.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if not {'native','duplicate_center','shift_plus','shift_minus','scale09','scale11'}.issubset(args.modes):
        print('COMPLETE',len(result),flush=True);return
    gains=[];dup=[];scale_errors=[]
    for r in result:
        if r['mode']!='native':continue
        get=lambda mode:next(s['D'] for s in result if s['point']==r['point'] and s['repeat']==r['repeat'] and s['mode']==mode)
        gains.append((get('shift_plus')-get('shift_minus'))/.06)
        dup.append(get('duplicate_center')-r['D'])
        scale_errors.extend([get('scale09')-r['D'],get('scale11')-r['D']])
    report['summary']=dict(shift_gain_median=float(np.median(gains)),shift_gain_p05_p95=np.percentile(gains,[5,95]).tolist(),
        duplicate_change_median_abs_px=float(np.median(abs(np.array(dup)))),
        spatial_scale_error_rmse_px=float(np.sqrt(np.mean(np.square(scale_errors)))))
    (args.out/'response.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('COMPLETE',report['summary'],flush=True)


if __name__=='__main__':main()
