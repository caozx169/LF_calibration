"""Compare cross9 angular strides 1/2/3 on the current 13x13 sensor data."""
from pathlib import Path
from types import SimpleNamespace
import argparse,json,sys,time
import cv2
import numpy as np
from probe_circle_v5 import OFFSETS,crop_origin,region_stats


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--base',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--strides',type=int,nargs='+',default=[1,2,3]);ap.add_argument('--points',type=int,nargs='+')
    ap.add_argument('--repeats',type=int,nargs='+',default=[1,2,3,4,5]);ap.add_argument('--cache-inputs',action='store_true')
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    sys.path[:0]=[str(args.repo/'src'),str(args.base/'code')]
    from lfdisp.lf.depth_models.lfdisp_v5 import LFDispV5Runtime
    from analyze_20261019_circle_disparity import build_sampling_maps,read_mono8
    import torch
    from omegaconf import OmegaConf
    torch.set_num_threads(4);cv2.setNumThreads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    asset=args.repo/'assets/models/lfdisp_v5_20260526_2'
    rt=LFDispV5Runtime();model,cfg=rt.load_model(SimpleNamespace(config_path=asset/'hparams.yaml',ckpt_path=asset/'last.ckpt',
             da_ckpt_dir=asset/'da_ckpts',use_visibility='config',gru_iters=None))
    model=model.eval().cuda();assert OmegaConf.to_container(cfg.model.viewspos)==OFFSETS
    centers=np.load(args.base/'mla_centers_ideal.npy');_,_,col,row=build_sampling_maps(centers)
    white=np.load(args.base.parent/'white_mean.npy');sampling={};white_records={}
    for k in args.strides:
        assert k in [1,2,3]
        offsets=np.asarray(OFFSETS)*k
        mx=np.array([centers[...,1]+du*col[0]+dv*row[0] for dv,du in offsets],np.float32)
        my=np.array([centers[...,0]+du*col[1]+dv*row[1] for dv,du in offsets],np.float32)
        wv=np.stack([cv2.remap(white,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for x,y in zip(mx,my)])
        scale=float(np.percentile(wv[wv>0],99.95));g=np.clip(wv/(scale+1e-6),0,1)
        floor=.8*g[4:5];gain=np.maximum(np.maximum(g,floor),1e-6)
        sampling[k]=(mx,my,gain)
        white_records[str(k)]=dict(actual_offsets_vu=offsets.tolist(),white_scale=scale,
            view_mean_white=[float(v.mean()) for v in wv],
            fraction_floor_active=[float(np.mean(v<floor[0])) for v in g])
    del white
    det=np.load(args.base/'circle_detections.npy')
    manifest=json.loads((args.base/'source_manifest.json').read_text())
    result=dict(checkpoint=str(asset/'last.ckpt'),model_name=cfg.name,white=white_records,
        preprocessing='Native 512x512 translated crop; white P99.95 and floor 0.8*center; /320; no resize; FP32; no new field warp',
        conventions={'selected_step':'Pass nominal +/-1,+/-2 to model; its output is per selected angular step; divide by stride for sensor-step units',
                     'sensor_step':'Pass actual physical grid offsets to model; output already per sensor angular step'},rows=[])
    for entry in manifest['frames']:
        p,rep=entry['point'],entry['repeat']
        if (args.points and p not in args.points) or rep not in args.repeats:continue
        raw=read_mono8(Path(entry['source'])).astype(np.float32)
        cx,cy,r=det[p-1,rep-1,4,:3];x0,y0=crop_origin(cx,cy,537,717);circle=[cx-x0,cy-y0,r]
        for k in args.strides:
            mx,my,gain=sampling[k]
            views=np.stack([cv2.remap(raw,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for x,y in zip(mx,my)])
            stack=np.clip(views/gain/320,0,1)[:,y0:y0+512,x0:x0+512]
            stack=np.ascontiguousarray(stack)
            stem=f'{p:02d}_{rep:02d}'
            if args.cache_inputs:
                path=args.out/f'inputs/stride{k}';path.mkdir(parents=True,exist_ok=True);np.save(path/f'{stem}.npy',stack)
            x=torch.from_numpy(stack)[None,:,None].repeat(1,1,3,1,1).cuda()
            for mode in (['selected_step'] if k==1 else ['selected_step','sensor_step']):
                pos=torch.tensor(OFFSETS,dtype=x.dtype,device=x.device)[None]*(1 if mode=='selected_step' else k)
                start=time.perf_counter()
                with torch.inference_mode():disp=model(x,pos)['disp'][0,0].float().cpu().numpy()
                assert disp.shape==(512,512) and np.isfinite(disp).all()
                factor=k if mode=='selected_step' else 1
                norm=disp/factor
                rec=dict(point=p,repeat=rep,stride=k,mode=mode,Z_m=manifest['distances_m'][p-1],
                    source=entry['source'],crop_xy=[x0,y0],circle_crop_xy_radius=list(map(float,circle)),
                    seconds=time.perf_counter()-start,stats_model_units=region_stats(disp,circle),stats_sensor_step=region_stats(norm,circle))
                result['rows'].append(rec)
                if rep==1:
                    path=args.out/f'maps/stride{k}_{mode}';path.mkdir(parents=True,exist_ok=True)
                    np.save(path/f'{stem}.npy',norm)
                    if mode=='selected_step':cv2.imwrite(str(path/f'{stem}_center.png'),np.rint(stack[4]*255).astype('uint8'))
        (args.out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
        print(f'point {p:02d} repeat {rep}: '+str({f"s{r['stride']}_{r['mode']}":round(r['stats_sensor_step']['inner60']['mean'],6) for r in result['rows'] if r['point']==p and r['repeat']==rep}),flush=True)
    print('COMPLETE',len(result['rows']),flush=True)


if __name__=='__main__':main()
