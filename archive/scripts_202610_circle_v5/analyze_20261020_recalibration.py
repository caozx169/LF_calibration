"""New white assets, fixed V5, 01-21 calibration and untouched 22-24 evaluation."""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import isotonic_regression

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from analyze_20261019_circle_disparity import white_stage, build_sampling_maps, extract_views, read_mono8, VIEW_OFFSETS
from circle_target_subpixel import locate_disk, measure_disk
from probe_circle_v5 import crop_origin


def save(path, obj):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def metrics(error):
    e=np.asarray(error,float)
    return dict(n=len(e),rmse_m=float(np.sqrt(np.mean(e*e))),mae_m=float(np.mean(abs(e))),
                max_abs_m=float(max(abs(e))),within_02_fraction=float(np.mean(abs(e)<=.2)))


def load_labels(args):
    candidates=list(args.root.glob('*.txt'))
    assert len(candidates)==1,candidates
    raw=candidates[0].read_bytes()
    try:text=raw.decode('utf-8-sig')
    except UnicodeDecodeError:text=raw.decode('gb18030')
    labels={int(p):float(z) for p,z in [line.split() for line in text.splitlines() if line.strip()]}
    assert sorted(labels)==list(range(1,25))
    original=dict(labels)
    changes=[]
    for correction in args.label_correction:
        point,value=correction.split('=');point=int(point);value=float(value)
        reason='User-authorized provisional change; original laser reading unconfirmed' if point in args.provisional_points else 'Explicit user confirmation'
        changes.append(dict(point=point,original_m=labels[point],corrected_m=value,reason=reason))
        labels[point]=value
    save(args.out/'labels.json',dict(source=str(candidates[0]),original=original,used=labels,corrections=changes,
                                  calibration_points=list(range(1,22)),test_points=[22,23,24]))
    return labels


def locate_anywhere(view):
    """Use the established detector first; search the full view if it cannot validate a disk."""
    try:
        measured=measure_disk(view)
        if measured['valid']:
            return measured
    except ValueError:
        pass
    lo,hi=np.percentile(view,[5,95])
    scaled=np.clip((view-lo)/max(hi-lo,1e-6)*255,0,255).astype(np.uint8)
    circles=cv2.HoughCircles(cv2.GaussianBlur(scaled,(5,5),1),cv2.HOUGH_GRADIENT,1,35,
                            param1=80,param2=40,minRadius=40,maxRadius=135)
    if circles is None:raise ValueError('No target found across the full view')
    valid=[]
    for cx,cy,r in circles[0][:12]:
        # Test the observed radius and the inner edge of the same annulus.
        for radius in [r,.75*r]:
            if min(cx-radius,cy-radius,view.shape[1]-1-cx-radius,view.shape[0]-1-cy-radius)<7:continue
            try:
                m=measure_disk(view,[cx,cy,radius])
                if m['valid']:valid.append(m)
            except ValueError:pass
    if not valid:raise ValueError('No geometrically valid bright-disk edge in the full view')
    return min(valid,key=lambda m:m['edge_rms'])


def prepare(args):
    labels=load_labels(args)
    if 'new' in args.assets:
        out=args.out/'white';out.mkdir(exist_ok=True)
        if not (out/'centers_ideal_yx.npy').exists():
            centers,white=white_stage(args.root,out,expected_count=3)
            print('WHITE_READY',json.dumps({k:white[k] for k in ['center_grid_shape_rows_cols','pitch_column_px','pitch_row_px','phase_residual_rms_px']}),flush=True)
    for name in args.assets:
        output=args.out/name;output.mkdir(exist_ok=True)
        for folder in ['inputs','qc']:(output/folder).mkdir(exist_ok=True)
        white_root=args.out/'white' if name=='new' else args.old_base
        center_file=white_root/'centers_ideal_yx.npy' if name=='new' else white_root/'validated_inner_disk/mla_centers_ideal.npy'
        centers=np.load(center_file)
        assert centers.ndim==3 and centers.shape[2]==2 and min(centers.shape[:2])>=512
        mx,my,*_=build_sampling_maps(centers)
        white_views=extract_views(np.load(white_root/'white_mean.npy'),mx,my)
        scale=float(np.percentile(white_views[white_views>0],99.95))
        gain=np.maximum(np.clip(white_views/(scale+1e-6),0,1),1e-6)
        gain=np.maximum(gain,.8*gain[4:5])
        rows=[];offsets=np.asarray(VIEW_OFFSETS)[:,::-1]
        for point in range(1,25):
            files=sorted((args.root/f'{point:02d}').glob('*.raw'))
            assert len(files)==3,(point,len(files))
            for repeat,path in enumerate(files,1):
                raw=read_mono8(path);views=extract_views(raw,mx,my)
                center=locate_anywhere(views[4]);seed=[center['cx'],center['cy'],center['radius']]
                det=[measure_disk(v,seed) for v in views]
                assert all(v['valid'] for v in det),(point,repeat,det)
                xy=np.array([[v['cx'],v['cy']] for v in det]);delta=xy-xy[4]
                circle_d=-float(np.sum(delta*offsets)/np.sum(offsets**2))
                cx,cy,rad=seed;x0,y0=crop_origin(cx,cy,*views.shape[1:])
                circle=[cx-x0,cy-y0,rad]
                assert min(circle[0]-.6*rad,circle[1]-.6*rad,511-circle[0]-.6*rad-3,511-circle[1]-.6*rad-3)>0
                normalized=np.clip(views/gain/320,0,1)
                stack=np.ascontiguousarray(normalized[:,y0:y0+512,x0:x0+512],dtype=np.float32)
                input_name=f'{point:02d}_{repeat:02d}.npy';np.save(output/'inputs'/input_name,stack)
                yy,xx=np.indices(views.shape[1:]);mask=(xx-cx)**2+(yy-cy)**2<(.6*rad)**2
                rows.append(dict(point=point,repeat=repeat,Z_m=labels[point],source=str(path),input=input_name,
                    role='calibration' if point<=21 else 'test',circle_full_xy_radius=seed,circle_crop_xy_radius=circle,
                    crop_xy=[x0,y0],circle_disparity=circle_d,circle_centers_xy=xy.tolist(),
                    edge_rms_px=[v['edge_rms'] for v in det],edge_coverage=[v['coverage'] for v in det],
                    raw_mean_dn=float(raw.mean()),roi_raw_p50_p90=np.percentile(views[4][mask],[50,90]).tolist(),
                    roi_normalized_p50_p90=np.percentile(normalized[4][mask],[50,90]).tolist(),
                    field_xy_normalized=[cx/(views.shape[2]-1),cy/(views.shape[1]-1)]))
                if repeat==1:
                    preview=cv2.cvtColor(np.rint(normalized[4]*255).astype(np.uint8),cv2.COLOR_GRAY2BGR)
                    cv2.circle(preview,(round(cx),round(cy)),round(rad),(0,200,255),1)
                    cv2.circle(preview,(round(cx),round(cy)),round(.6*rad),(0,255,0),1)
                    cv2.putText(preview,f'{point:02d} ({cx:.1f}, {cy:.1f})',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),1)
                    cv2.imwrite(str(output/'qc'/f'{point:02d}.png'),preview)
            save(output/'observations.json',dict(asset_set=name,white_root=str(white_root),grid_shape=list(centers.shape),
                 white_scale=scale,normalization='white P99.95, floor=0.8*center, /320, fixed ROI radius 0.6',rows=rows))
            print('PREPARED',name,point,'circle_D',round(float(np.median([r['circle_disparity'] for r in rows[-3:]])),6),
                  'xy',np.round(rows[-1]['circle_full_xy_radius'][:2],2).tolist(),flush=True)
        images=[cv2.resize(cv2.imread(str(output/'qc'/f'{p:02d}.png')),(358,268)) for p in range(1,25)]
        cv2.imwrite(str(output/'target_positions_contact.jpg'),cv2.vconcat([cv2.hconcat(images[i:i+4]) for i in range(0,24,4)]))


def infer(args):
    import torch
    from probe_circle_phase_average import predict_phases
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    sys.path.insert(0,str(args.repo/'src'))
    from lfdisp.lf.depth_models.lfdisp_v5 import LFDispV5Runtime
    asset=args.repo/'assets/models/lfdisp_v5_20260526_2'
    weights=args.candidate if args.model=='adapted' else asset
    runtime=LFDispV5Runtime()
    model,cfg=runtime.load_model(SimpleNamespace(config_path=weights/'hparams.yaml',ckpt_path=weights/'last.ckpt',
          da_ckpt_dir=asset/'da_ckpts',use_visibility='config',gru_iters=None))
    assert cfg.name=='V5View81PB';model=model.eval().cuda()
    offsets=[(0,0),(1,1),(2,2),(3,3)]
    for name in args.assets:
        observations=read(args.out/name/'observations.json');rows=[];start=time.perf_counter()
        for row in observations['rows']:
            labels=read(args.out/'labels.json')['used']
            row=dict(row,Z_m=labels[str(row['point'])])
            stack=np.load(args.out/name/'inputs'/row['input'])
            values,_=predict_phases(model,stack,row['circle_crop_xy_radius'],2,phase_offsets=offsets)
            rows.append(dict(row,native=values[0],mean4=float(np.mean(values)),phase_disparities=values))
            if row['repeat']==3:
                print('INFERRED',args.model,name,row['point'],'mean4',round(float(np.median([r['mean4'] for r in rows[-3:]])),6),
                      'elapsed',round(time.perf_counter()-start,1),flush=True)
                save(args.out/name/f'{args.model}_predictions.json',dict(model=args.model,checkpoint=str(weights/'last.ckpt'),
                     offsets_xy=offsets,asset_set=name,rows=rows,complete=len(rows)==72))


def fit_predict(z,d,xy,kind):
    if kind=='circle_pchip':
        order=np.argsort(d);x=d[order];y=1/z[order]
        assert len(np.unique(x))==len(x)
        y=isotonic_regression(y,increasing=True).x
        curve=PchipInterpolator(x,y,extrapolate=True)
        return lambda dd,pp: 1/curve(dd),dict(kind=kind,disparity_knots=x.tolist(),inverse_distance_knots=y.tolist())
    design=np.c_[1/z,np.ones(len(z))]
    if kind=='inverse2_x':design=np.c_[design,xy[:,0]-.5]
    if kind=='inverse2_xy':design=np.c_[design,xy-.5]
    coeff=np.linalg.lstsq(design,d,rcond=None)[0]
    def predict(dd,pp):
        intercept=coeff[1]
        if kind=='inverse2_x':intercept=intercept+(pp[:,0]-.5)*coeff[2]
        if kind=='inverse2_xy':intercept=intercept+(pp-.5)@coeff[2:]
        return coeff[0]/(dd-intercept)
    scaled=design/np.maximum(np.linalg.norm(design,axis=0),1e-12)
    return predict,dict(kind=kind,coefficients=coeff.tolist(),design_condition=float(np.linalg.cond(scaled)),
                        formula={'inverse2':'D=A/Z+C','inverse2_x':'D=A/Z+C+Bx*(x_normalized-0.5)',
                                 'inverse2_xy':'D=A/Z+C+Bx*(x_normalized-0.5)+By*(y_normalized-0.5)'}[kind])


def evaluate_rows(rows,feature,kind,exclude_train=()):
    points=range(1,25)
    z=np.array([next(r['Z_m'] for r in rows if r['point']==p) for p in points])
    d=np.array([np.median([r[feature] for r in rows if r['point']==p]) for p in points])
    xy=np.array([np.median([r['field_xy_normalized'] for r in rows if r['point']==p],axis=0) for p in points])
    train=np.array([i for i in range(21) if i+1 not in exclude_train]);f,fit=fit_predict(z[train],d[train],xy[train],kind)
    prediction=f(d,xy)
    cv=[]
    for held in train:
        subset=train[train!=held];fn,_=fit_predict(z[subset],d[subset],xy[subset],kind)
        pred=float(fn(d[held:held+1],xy[held:held+1])[0]);cv.append(dict(point=int(held+1),Z_m=float(z[held]),prediction_m=pred,error_m=pred-z[held]))
    frame=[]
    for row in rows:
        pred=float(f(np.array([row[feature]]),np.array([row['field_xy_normalized']]))[0])
        frame.append(dict(point=row['point'],repeat=row['repeat'],Z_m=row['Z_m'],prediction_m=pred,error_m=pred-row['Z_m']))
    test=[r for r in frame if r['point']>=22]
    point_rows=[dict(point=p,Z_m=float(z[p-1]),disparity=float(d[p-1]),xy_normalized=xy[p-1].tolist(),
                     prediction_m=float(prediction[p-1]),error_m=float(prediction[p-1]-z[p-1])) for p in points]
    return dict(feature=feature,fit=fit,train_points=(train+1).tolist(),test_points=[22,23,24],
        training_point_metrics=metrics(prediction[train]-z[train]),training_lodo_metrics=metrics([r['error_m'] for r in cv]),
        test_point_metrics=metrics(prediction[21:]-z[21:]),test_frame_metrics=metrics([r['error_m'] for r in test]),
        points=point_rows,frames=frame,training_lodo=cv,
        field_limits_training_xy=[xy[train].min(0).tolist(),xy[train].max(0).tolist()],
        field_test_outside_training_box=np.any((xy[21:]<xy[train].min(0))|(xy[21:]>xy[train].max(0)),axis=1).tolist())


def evaluate(args):
    labels=load_labels(args) if args.label_correction else {int(k):v for k,v in read(args.out/'labels.json')['used'].items()}
    def corrected(rows):return [dict(row,Z_m=labels[row['point']]) for row in rows]
    results={}
    for name in args.assets:
        observations=corrected(read(args.out/name/'observations.json')['rows']);assert len(observations)==72
        for feature,kind in [('circle_disparity','inverse2'),('circle_disparity','circle_pchip'),('circle_disparity','inverse2_xy')]:
            results[f'{name}/circle/{kind}']=evaluate_rows(observations,feature,kind)
        for model in ['adapted','original']:
            path=args.out/name/f'{model}_predictions.json'
            if not path.exists():continue
            data=read(path)
            if not data['complete']:continue
            for feature in ['native','mean4']:
                for kind in ['inverse2','inverse2_x','inverse2_xy']:
                    results[f'{name}/{model}/{feature}/{kind}']=evaluate_rows(corrected(data['rows']),feature,kind)
            if model=='adapted':
                base_rows=corrected(data['rows'])
                results[f'{name}/{model}/mean4/sensitivity_exclude19']=evaluate_rows(base_rows,'mean4','inverse2',exclude_train=[19])
                original19=[dict(row,Z_m=27.737) if row['point']==19 else row for row in base_rows]
                results[f'{name}/{model}/mean4/sensitivity_original19']=evaluate_rows(original19,'mean4','inverse2')
                for kind in ['inverse2_x','inverse2_xy']:
                    results[f'{name}/{model}/mean4/{kind}_exclude19']=evaluate_rows(base_rows,'mean4',kind,exclude_train=[19])
                    results[f'{name}/{model}/mean4/{kind}_original19']=evaluate_rows(original19,'mean4',kind)
    save(args.out/'calibration_results.json',dict(protocol='All coefficients fit only points 01-21, median of three frame disparities; 22-24 never used for fitting. Primary method: new/adapted/mean4/inverse2. Field correction and other observers are secondary diagnostics.',results=results))
    for name,r in results.items():
        print('RESULT',name,'LODO',round(r['training_lodo_metrics']['rmse_m'],4),'TEST',r['test_frame_metrics'],flush=True)
        print('TEST_POINTS',[(x['point'],round(x['prediction_m'],4),round(x['error_m'],4)) for x in r['points'][21:]],flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['prepare','infer','evaluate'],required=True)
    p.add_argument('--root',type=Path,default=Path('D:/20261020'));p.add_argument('--out',type=Path,default=Path('D:/20261020_analysis'))
    p.add_argument('--old-base',type=Path,default=Path('D:/20261019_analysis'))
    p.add_argument('--repo',type=Path,default=Path('D:/LFdisp_repro_20260924/bundle'))
    p.add_argument('--candidate',type=Path,default=Path('D:/20261019_analysis/explore_21pt/final_all21_spatial'))
    p.add_argument('--assets',nargs='+',choices=['new','old'],default=['new'])
    p.add_argument('--model',choices=['adapted','original'],default='adapted')
    p.add_argument('--label-correction',nargs='*',default=[])
    p.add_argument('--provisional-points',nargs='*',type=int,default=[])
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(2)
    {'prepare':prepare,'infer':infer,'evaluate':evaluate}[args.stage](args)


if __name__=='__main__':main()
