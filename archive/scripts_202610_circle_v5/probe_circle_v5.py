"""Offline V5View81PB disparity on the 1019 laser and 1029 LiDAR circle data."""
from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np

OFFSETS=[[-2,0],[-1,0],[0,-2],[0,-1],[0,0],[0,1],[0,2],[1,0],[2,0]]


def crop_origin(cx,cy,h,w,size=512):
    return max(0,min(w-size,int(round(cx))-size//2)),max(0,min(h-size,int(round(cy))-size//2))


def region_stats(disp,circle):
    cx,cy,r=circle;yy,xx=np.indices(disp.shape);result={}
    for name,factor in [('inner60',.6),('inner80',.8)]:
        mask=(xx-cx)**2+(yy-cy)**2<(factor*r)**2
        values=disp[mask];assert values.size>100 and np.isfinite(values).all()
        result[name]=dict(n_pixels=int(values.size),mean=float(values.mean()),median=float(np.median(values)),
                         std=float(values.std()),p05=float(np.percentile(values,5)),p95=float(np.percentile(values,95)))
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--current-base',type=Path,required=True);ap.add_argument('--historical-dir',type=Path)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--points',type=int,nargs='+')
    ap.add_argument('--repeats',type=int,nargs='+',default=[1,2,3,4,5]);ap.add_argument('--skip-current',action='store_true')
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True);(args.out/'disparities').mkdir(exist_ok=True)
    (args.out/'previews').mkdir(exist_ok=True)
    sys.path.insert(0,str(args.repo/'src'))
    from lfdisp.lf.depth_models.lfdisp_v5 import LFDispV5Runtime
    import torch
    from omegaconf import OmegaConf
    torch.set_num_threads(4);cv2.setNumThreads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    asset=args.repo/'assets/models/lfdisp_v5_20260526_2'
    runtime=LFDispV5Runtime()
    model,cfg=runtime.load_model(SimpleNamespace(config_path=asset/'hparams.yaml',ckpt_path=asset/'last.ckpt',
            da_ckpt_dir=asset/'da_ckpts',use_visibility='config',gru_iters=None))
    assert cfg.name=='V5View81PB' and OmegaConf.to_container(cfg.model.viewspos)==OFFSETS
    model=model.eval().cuda()
    run=dict(checkpoint=str(asset/'last.ckpt'),checkpoint_bytes=(asset/'last.ckpt').stat().st_size,
        config=str(asset/'hparams.yaml'),runtime_source=str(runtime.runtime_source),name=cfg.name,
        model_config=OmegaConf.to_container(cfg.model,resolve=True),torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0),precision='FP32, TF32 disabled, no autocast or torch.compile',
        crop='512x512, translated crop only, no spatial resize; grayscale repeated into 3 channels',
        disparity='Native model output, source lookup at (y-d*dv, x-d*du); same sign as measured circle D',
        roi='Fixed inner 0.6-radius disk; inner0.8 is secondary sensitivity, no depth-error selection',rows=[])
    print('MODEL_LOADED',cfg.name,flush=True)

    def infer(stack,circle,meta):
        assert stack.shape==(9,512,512) and np.isfinite(stack).all()
        x=torch.from_numpy(np.ascontiguousarray(stack)).unsqueeze(0).unsqueeze(2).repeat(1,1,3,1,1).cuda()
        start=time.perf_counter()
        with torch.inference_mode():
            output=model(x)
            disp=output['disp'][0,0].float().cpu().numpy()
        seconds=time.perf_counter()-start
        assert disp.shape==(512,512) and np.isfinite(disp).all()
        name=f'{meta["dataset"]}_{meta["point"]:02d}_{meta["repeat"]:02d}_{meta["variant"]}'
        np.save(args.out/'disparities'/f'{name}.npy',disp)
        row=dict(**meta,seconds=seconds,circle_crop_xy_radius=list(map(float,circle)),
                 input_range=[float(stack.min()),float(stack.max())],output_range=[float(disp.min()),float(disp.max())],
                 stats=region_stats(disp,circle),map=f'disparities/{name}.npy')
        run['rows'].append(row)
        (args.out/'results.json').write_text(json.dumps(run,indent=2,allow_nan=False),encoding='utf-8')
        if meta['repeat']==1:
            preview=cv2.cvtColor(np.rint(np.clip(stack[4],0,1)*255).astype('uint8'),cv2.COLOR_GRAY2BGR)
            cv2.circle(preview,tuple(np.rint(circle[:2]).astype(int)),int(round(.6*circle[2])),(0,220,0),1)
            cv2.imwrite(str(args.out/'previews'/f'{name}.png'),preview)
        print(name,'Dmean',round(row['stats']['inner60']['mean'],6),'Dmedian',round(row['stats']['inner60']['median'],6),
              'seconds',round(seconds,3),flush=True)

    if not args.skip_current:
        sys.path.insert(0,str(args.current_base/'code'))
        from analyze_20261019_circle_disparity import build_sampling_maps
        white=np.load(args.current_base.parent/'white_mean.npy')
        mx,my,*_=build_sampling_maps(np.load(args.current_base/'mla_centers_ideal.npy'))
        white_views=np.stack([cv2.remap(white,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for x,y in zip(mx,my)])
        scale=float(np.percentile(white_views[white_views>0],99.95))
        gain=np.clip(white_views/(scale+1e-6),0,1)
        gain=np.maximum(gain,.8*gain[4:5]);gain=np.maximum(gain,1e-6)
        run['current_normalizations']={'raw255':'sampled raw / 255, clipped to [0,1]',
            'white320':'sampled raw / normalized white gain / 320, clipped to [0,1]; white P99.95, floor=0.8*center, matching deployed photometric convention',
            'white_scale':scale,'geometric_correction':'Only this 13x13 white MLA grid; no field map from another camera'}
        det=np.load(args.current_base/'circle_detections.npy')
        manifest=json.loads((args.current_base/'source_manifest.json').read_text(encoding='utf-8'))
        del white
        for entry in manifest['frames']:
            p,rep=entry['point'],entry['repeat']
            if (args.points and p not in args.points) or rep not in args.repeats:continue
            views=np.load(args.current_base/'views_cross9'/entry['stack'])
            cx,cy,r=det[p-1,rep-1,4,:3];x0,y0=crop_origin(cx,cy,*views.shape[1:]);circle=[cx-x0,cy-y0,r]
            for variant,stack in [('raw255',np.clip(views/255,0,1)),('white320',np.clip(views/gain/320,0,1))]:
                infer(stack[:,y0:y0+512,x0:x0+512],circle,
                    dict(dataset='20261019',point=p,repeat=rep,variant=variant,reference_depth_m=manifest['distances_m'][p-1],
                         reference='Recorded laser range',source=entry['source'],stack=entry['stack'],crop_xy=[x0,y0]))
    if args.historical_dir:
        manifest=json.loads((args.historical_dir/'manifest.json').read_text(encoding='utf-8'))
        run['historical_manifest']=manifest
        for entry in manifest['rows']:
            views=np.load(args.historical_dir/entry['input'])['views']
            infer(views,entry['circle_crop_xy_radius'],dict(dataset='20251029',point=entry['point'],repeat=1,
                  variant='saved01',reference_depth_m=entry['Z_reference'],reference='Archived projected LiDAR map',
                  source=entry['source'],crop_xy=entry['crop_xy']))
    print('COMPLETE',len(run['rows']),flush=True)


if __name__=='__main__':main()
