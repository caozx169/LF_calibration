"""E30 model/LK9 paired comparison with shared training and scoring corners.

Both observers consume the same cross +/-1,+/-2 angular set. Each gets its own
train-fold scalar A/C and 4x3 output-D correction on the SAME finite training
corners, followed by scoring on the intersection of all four positive inverses.
"""
from __future__ import annotations

from configs.contracts import resolve_runtime_path
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import scripts.calibration_validation.common.historical_corner_expansion as H
import scripts.calibration_validation.common.history_model_batch as M


def invert(d, ac):
    with np.errstate(divide='ignore', invalid='ignore'):
        z=ac[0]/(d-ac[1])
    z[~np.isfinite(z)|(z<=0)]=np.nan
    return z


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=M.OUT)
    ap.add_argument('--prediction-subdir',default='predictions')
    ap.add_argument('--report-subdir',default='comparison_lk9')
    ap.add_argument('--datasets',nargs='*')
    args=ap.parse_args()
    out=args.out/args.report_subdir;out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((args.out/'inputs/manifest.json').read_text(encoding='utf-8'))
    tracking=json.loads((H.DEFAULT_OUT/'tracking_manifest.json').read_text(encoding='utf-8'))
    tracks={(t['dataset'],t['key']):t for t in tracking if 'error' not in t}
    names=sorted(set(e['dataset'] for e in manifest['entries']))
    if args.datasets:names=[n for n in names if n in args.datasets]
    cols=np.flatnonzero((np.abs(H.OFFSETS).max(1)<=2)&(np.abs(H.OFFSETS).sum(1)>0))
    rows,fits,statuses=[] ,[],[]
    for ds in names:
        refs,folds,sanity=H.get_references(ds)
        mm=M.roster(ds);frames={};missed=[]
        for e in [e for e in manifest['entries'] if e['dataset']==ds]:
            key=e['key'];pred=args.out/args.prediction_subdir/ds/(e['sample_id']+'.npz')
            track=tracks.get((ds,key))
            if track is None:
                alternatives=[t for (d,k),t in tracks.items() if d==ds and Path(k).name==Path(key).name]
                if len(alternatives)==1:track=alternatives[0]
            if not pred.exists() or track is None:
                missed.append(key);continue
            with np.load(pred) as a:
                model_D,xy=a['D_model'],a['xy']
            with np.load(resolve_runtime_path(track['cache'])) as a:
                pts=a['tracked'].astype(float)
            assert pts.shape[0]==len(xy)
            assert np.array_equal(pts[:,:,H.CENTER],xy,equal_nan=True),(ds,key,'LK seed identity mismatch')
            dd=H.disparity(pts)[:,cols]
            counts=np.isfinite(dd).sum(1);good=counts>=6
            lk_D=np.divide(np.nansum(dd,axis=1),counts,out=np.full(len(dd),np.nan),where=counts>0)
            lk_D[~good]=np.nan
            both_D=np.isfinite(model_D)&np.isfinite(lk_D)
            Dcorr=float(np.corrcoef(model_D[both_D],lk_D[both_D])[0,1]) if both_D.sum()>=3 and np.std(model_D[both_D])>0 and np.std(lk_D[both_D])>0 else None
            ref=refs[(folds[key],key)]
            assert np.nanmax(np.abs(xy-ref['xy']))<1e-6
            frames[key]=dict(key=key,xy=xy,model=model_D,lk9=lk_D,D_correlation=Dcorr,
                             median_abs_D_difference_px=float(np.median(abs(model_D[both_D]-lk_D[both_D]))) if both_D.any() else None,
                             w=e['shape'][2],h=e['shape'][1])
        for m in mm:
            fold=m['fold'];train=[frames[k] for k in m['train_keys'] if k in frames];test=[frames[k] for k in m['test_keys'] if k in frames]
            if len(train)<5 or not test:continue
            xy=np.concatenate([f['xy'] for f in train])
            bx=np.concatenate([M.bid(f['xy'],f['w'],f['h'])[0] for f in train]);by=np.concatenate([M.bid(f['xy'],f['w'],f['h'])[1] for f in train])
            commonD=np.concatenate([np.isfinite(f['model'])&np.isfinite(f['lk9']) for f in train])
            for tr in ['pnp','sl']:
                z=np.concatenate([refs[(fold,f['key'])][tr+'_z'] for f in train])
                if tr=='sl':z=np.where(np.concatenate([refs[(fold,f['key'])]['valid_mask'] for f in train]),z,np.nan)
                z=np.where(commonD,z,np.nan)
                calibrations={}
                for observer in ['model','lk9']:
                    d=np.concatenate([f[observer] for f in train])
                    raw=M.fit_curve(z,d);off,field=M.fit_field(z,d,xy,1,1,blocks=(bx,by))
                    calibrations[observer]=(raw,off,field)
                    fits.append(dict(dataset=ds,fold=fold,train_ref=tr,observer=observer,raw_ac=raw,field_ac=field,off=off,
                                     shared_training_points=int((np.isfinite(z)&(z>0)).sum()),
                                     train_keys=[f['key'] for f in train],test_keys=[f['key'] for f in test]))
                for f in test:
                    ref=refs[(fold,f['key'])];bxi,byi=M.bid(f['xy'],f['w'],f['h']);predictions={}
                    for observer,(raw,off,field) in calibrations.items():
                        predictions[(observer,'raw')]=invert(f[observer],raw)
                        predictions[(observer,'dspace')]=invert(f[observer]-off[bxi,byi],field)
                    reference_mask=ref['valid_mask']&np.isfinite(ref['pnp_z'])&np.isfinite(ref['sl_z'])&(ref['pnp_z']>0)&(ref['sl_z']>0)&np.isfinite(f['xy']).all(1)
                    common=reference_mask.copy()
                    for pred in predictions.values():common&=np.isfinite(pred)
                    for (observer,state),pred in predictions.items():
                        other=predictions[('lk9' if observer=='model' else 'model',state)]
                        for ev in ['pnp','sl']:
                            err=pred-ref[ev+'_z']
                            rows.append(dict(dataset=ds,key=f['key'],fold=fold,train_ref=tr,eval_ref=ev,observer=observer,state=state,
                                             n_reference=int(reference_mask.sum()),n_common=int(common.sum()),
                                             mae=float(np.mean(abs(err[common]))) if common.any() else None,
                                             bias=float(np.mean(err[common])) if common.any() else None,
                                             median_abs_prediction_difference_mm=float(np.median(abs(pred[common]-other[common]))) if common.any() else None,
                                             median_abs_D_difference_px=f['median_abs_D_difference_px'],D_correlation=f['D_correlation'],
                                             median_D_model_minus_LK9=float(np.nanmedian(f['model']-f['lk9']))))
        statuses.append(dict(dataset=ds,frames=len(frames),missing=missed,reference_chain_sanity_mm=sanity,
                             nominal_conflict_or_duplicate_branch=ds in M.CONFLICTS))
        print('paired comparison',ds,len(frames),flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'per_frame.csv',index=False)
    summaries=[]
    for (ds,tr,ev,state),g in df.groupby(['dataset','train_ref','eval_ref','state']) if len(df) else []:
        pivot=g.pivot(index='key',columns='observer',values='mae').dropna()
        if not len(pivot):continue
        delta=pivot.model-pivot.lk9
        summaries.append(dict(dataset=ds,train_ref=tr,eval_ref=ev,state=state,n=len(pivot),
                              model_mae=float(pivot.model.mean()),LK9_mae=float(pivot.lk9.mean()),
                              mean_model_minus_LK9=float(delta.mean()),median_model_minus_LK9=float(delta.median()),
                              model_wins=int((delta<0).sum()),p=float(wilcoxon(delta).pvalue) if np.any(delta) else 1.,
                              common_points=int(g[g.observer=='model'].n_common.sum()),
                              requested_points=int(g[g.observer=='model'].n_reference.sum()),
                              median_of_frame_median_abs_D_difference_px=float(g[g.observer=='model'].median_abs_D_difference_px.median()),
                              median_D_correlation=float(g[g.observer=='model'].D_correlation.median()),
                              median_of_frame_median_abs_prediction_difference_mm=float(g[g.observer=='model'].median_abs_prediction_difference_mm.median())))
    pd.DataFrame(summaries).to_csv(out/'summary.csv',index=False)
    M.dump(out/'fits.json',fits)
    M.dump(out/'summary.json',dict(protocol='same source frames/angular cross9; model vs seeded LK9; shared finite training corners; own train-only scalar A/C and 4x3 D field; score intersection of all four states and both references',
                                 prediction_subdir=args.prediction_subdir,datasets=statuses,results=summaries,
                                 limits=['This is observer-plus-scalar-calibration performance, not a metrology truth ranking.',
                                         'Spatial field and curve parameters are refit separately for each observer on the same training corners.',
                                         'A small MAE difference does not imply small pointwise prediction differences.',
                                         'LK retains its per-page percentile normalization; model follows the explicitly named intensity branch. This is a processing-pipeline comparison, not an isolated network-capacity test.',
                                         'Existing E25 production37/LK13 numbers use other angular aggregation and fitting weights.']))


if __name__=='__main__':main()
