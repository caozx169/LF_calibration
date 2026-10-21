"""Load a complete adapted checkpoint through the deployed V5 runtime on P16."""
from pathlib import Path
from types import SimpleNamespace
import argparse,json,sys
import numpy as np


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--inputs',type=Path,required=True);ap.add_argument('--candidate',type=Path,required=True)
    args=ap.parse_args();sys.path.insert(0,str(args.repo/'src'))
    import torch
    from lfdisp.lf.depth_models.lfdisp_v5 import LFDispV5Runtime
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    asset=args.repo/'assets/models/lfdisp_v5_20260526_2'
    rt=LFDispV5Runtime();model,cfg=rt.load_model(SimpleNamespace(config_path=args.candidate/'hparams.yaml',
        ckpt_path=args.candidate/'last.ckpt',da_ckpt_dir=asset/'da_ckpts',use_visibility='config',gru_iters=None))
    model=model.eval().cuda();assert cfg.name=='V5View81PB'
    data=json.loads((args.candidate/'results.json').read_text());run=data['runs'][0]
    assert run['fold']==-1 and len(run['training_frame_visits'])==105 and min(run['training_frame_visits'].values())>0
    final=run['checkpoints'][-1];expected={(r['point'],r['repeat']):r['D'] for r in final['predictions']}
    rows=json.loads((args.inputs/'results.json').read_text())['rows']
    rows=[r for r in rows if r['stride']==1 and r['mode']=='selected_step'];yy,xx=np.indices((512,512))
    measured=[];errors=[];a,c=final['coefficients']
    with torch.inference_mode():
        for r in rows:
            p,rep=r['point'],r['repeat'];cx,cy,rad=r['circle_crop_xy_radius']
            stack=np.load(args.inputs/f'inputs/stride1/{p:02d}_{rep:02d}.npy')
            x=torch.from_numpy(stack)[None,:,None].repeat(1,1,3,1,1).cuda()
            disp=model(x)['disp'][0,0].cpu().numpy();assert disp.shape==(512,512) and np.isfinite(disp).all()
            values=disp[(xx-cx)**2+(yy-cy)**2<(.6*rad)**2];d=float(values.mean())
            errors.append(d-expected[(p,rep)])
            measured.append(dict(point=p,repeat=rep,D=d,Z_m=r['Z_m'],predicted_m=float(a/(d-c)),spatial_std=float(values.std())))
    max_delta=float(max(abs(np.array(errors))));assert max_delta<2e-5,max_delta
    base=torch.load(asset/'last.ckpt',map_location='cpu',weights_only=False)['state_dict']
    adapted=torch.load(args.candidate/'last.ckpt',map_location='cpu',weights_only=False)['state_dict']
    changed=[k for k in adapted if not torch.equal(adapted[k],base[k])]
    prefixes=('model.update_block.','model.cnet.','model.feat_compress.','model.mask_enhanced.')
    if data['arguments']['module']=='full':prefixes+=('model.encoder.',)
    assert changed and all(k.startswith(prefixes) for k in changed)
    encoder_unchanged=all(torch.equal(adapted[k],base[k]) for k in adapted if k.startswith('model.encoder.'))
    dav2_unchanged=all(torch.equal(adapted[k],base[k]) for k in adapted if k.startswith('model.vit.'))
    assert dav2_unchanged and (data['arguments']['module']=='full' or encoder_unchanged)
    report=dict(status='PASS',runtime=str(rt.runtime_source),torch=torch.__version__,gpu=torch.cuda.get_device_name(),
        frames=105,max_disparity_difference_from_training_host_px=max_delta,
        changed_tensors=len(changed),frozen_parameters_unchanged=True,encoder_unchanged=encoder_unchanged,dav2_unchanged=dav2_unchanged,
        training_frames_visited=105,minimum_frame_visits=min(run['training_frame_visits'].values()),
        maximum_frame_visits=max(run['training_frame_visits'].values()),rows=measured)
    (args.candidate/'p16_runtime_verification.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('PASS',max_delta,'changed tensors',len(changed),'visits',report['minimum_frame_visits'],report['maximum_frame_visits'],flush=True)


if __name__=='__main__':main()
