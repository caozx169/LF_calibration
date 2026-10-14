"""E30 compact selected-view inputs and fold-wise historical model evaluation.

Only nine model-consumed pages are copied, with their ORIGINAL dtype/intensity.
The audited E25 source binding is reused; this does not invent a new view grid.
Prediction files store corner samples, avoiding large redundant dense outputs.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import wilcoxon
import tifffile

import scripts.calibration_validation.common.corner_2x2_half_table as C
from scripts.calibration_validation.common.validate_pnp_sl_reference import dump

ROOT = Path(__file__).resolve().parents[3]
CACHE = RUNS_ROOT / 'calibration/20260930_all_sl'
OUT = RUNS_ROOT / 'calibration/20261009_history_model_batch'
INV = RUNS_ROOT / 'calibration/20261009_historical_corner_expansion/inventory.json'
VIEWS = np.array([[-2,0],[-1,0],[0,-2],[0,-1],[0,0],[0,1],[0,2],[1,0],[2,0]])
PAGES = ((VIEWS[:,0]+4)*9+VIEWS[:,1]+4).tolist()
CONFLICTS = {'20241025','20241126','20250414','legacy_tmp'}
REFERENCE_SCHEME = 'interleaved5'


def roster(ds):
    models = json.loads((CACHE/ds/'extrinsic_verified/models.json').read_text(encoding='utf-8'))
    return [m for m in models if m['kd_mode']=='train_radial2' and m['scheme']==REFERENCE_SCHEME]


def prepare(out, datasets, pilot):
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads(INV.read_text(encoding='utf-8'))
    available = {}
    for row in rows:
        if row['selected_file'] is not None and row['kd_status']=='train_radial2':
            available.setdefault(row['dataset'], []).append(row)
    entries, excluded = [], []
    names = datasets or sorted(available)
    # The first input is an E10 raw numerical anchor, rather than a new family.
    names = sorted(names, key=lambda n:(n!='20251222', n))
    for ds in names:
        mm = roster(ds)
        allowed = set(k for m in mm for k in m['test_keys'])
        for row in available.get(ds, []):
            key = row['key']
            if key not in allowed:
                alternatives = [k for k in allowed if Path(k).stem==Path(key).stem]
                if len(alternatives)!=1:
                    excluded.append(dict(dataset=ds, key=key, reason='No unique reference-roster key'))
                    continue
                key = alternatives[0]
            if pilot and (ds!='20251222' or Path(key).stem!='00002'):
                continue
            sample = key.replace('/', '__')
            path = out/'inputs'/ds/(sample+'.npz')
            path.parent.mkdir(parents=True, exist_ok=True)
            entry = dict(dataset=ds, key=key, sample_id=sample,
                         input_npz=str(Path(ds)/(sample+'.npz')).replace('\\','/'),
                         original_stack=row['selected_file'], original_source=row['source_file'],
                         source_center_page_1based=row.get('source_center_page_1based'),
                         source_mapping_status=row.get('source_mapping_status'),
                         nominal_conflict_or_duplicate_branch=ds in CONFLICTS,
                         anchor=ds=='20251222' and Path(key).stem=='00002')
            if not path.exists():
                with tifffile.TiffFile(row['selected_file']) as tf:
                    assert len(tf.pages)==81
                    views = np.stack([tf.pages[i].asarray() for i in PAGES])
                xy = np.asarray(row['seed_xy'], float)
                xy[~np.asarray(row['seed_valid'], bool)] = np.nan
                np.savez_compressed(path, views=views, xy=xy)
            with np.load(path, allow_pickle=False) as a:
                v = a['views']
                sampled=v[:,::16,::16]
                entry.update(shape=list(v.shape), dtype=str(v.dtype),
                             intensity_quantiles_sampled=np.nanpercentile(sampled, [0, 1, 50, 99, 100]).tolist(),
                             intensity_min_max=[float(np.nanmin(v)),float(np.nanmax(v))],
                             bytes=path.stat().st_size)
            entries.append(entry)
        print('prepared', ds, len([e for e in entries if e['dataset']==ds]), flush=True)
    dump(out/'inputs/manifest.json', dict(
        pages_zero_based=PAGES, viewspos_vu=VIEWS, entries=entries, excluded=excluded,
        preprocessing='Original selected nine TIFF pages; normalization handled only by original RealMetaDataset. No photometric, field, resize or crop operation.'))


def fit_curve(z, d):
    ok = np.isfinite(z)&np.isfinite(d)&(z>0)
    if ok.sum()<50 or np.ptp(1000/z[ok])<1e-8:
        return np.array([np.nan,np.nan])
    x = np.c_[1000/z[ok], np.ones(ok.sum())]
    start = np.linalg.lstsq(x, d[ok], rcond=None)[0]
    fit = least_squares(lambda ac: x@ac-d[ok], start, loss='soft_l1', f_scale=.3)
    return np.array([fit.x[0]*1000,fit.x[1]])


def bid(xy, w, h):
    valid = np.isfinite(xy).all(1)
    px=np.where(valid,xy[:,0]-1,0);py=np.where(valid,xy[:,1]-1,0)
    return np.clip((px/(w/4)).astype(int),0,3),np.clip((py/(h/3)).astype(int),0,2)


def fit_field(z, d, xy, w, h, blocks=None):
    z=np.where(np.isfinite(z)&(z>0),z,np.nan)
    bx,by=bid(xy,w,h) if blocks is None else blocks
    off=np.zeros((4,3));dc=d.copy()
    for _ in range(2):
        a,c=fit_curve(z,dc);resid=dc-(a/z+c)
        for ix in range(4):
            for iy in range(3):
                m=(bx==ix)&(by==iy)&np.isfinite(resid)
                if m.sum()>=10:
                    shift=float(np.median(resid[m]));off[ix,iy]+=shift;dc[m]-=shift
    return off,fit_curve(z,dc)


def evaluate_dataset(ds, entries, out, prediction_subdir='predictions', evaluation_dir=None):
    mm=roster(ds)
    C.DATASET=ds
    if REFERENCE_SCHEME=='interleaved5':
        refs,fold_of,sanity=C.load_references(CACHE/ds/'extrinsic_verified/models.json',
                                             CACHE/'camera_observations.json',CACHE/ds/'sl_native')
    else:
        import scripts.calibration_validation.common.historical_corner_expansion as H
        H.REFERENCE_SCHEME=REFERENCE_SCHEME
        refs,fold_of,sanity=H.get_references(ds)
    frames=[];failures=[]
    for e in entries:
        p=out/prediction_subdir/ds/(e['sample_id']+'.npz')
        if not p.exists():
            failures.append(dict(key=e['key'],reason='No successful model output'));continue
        try:
            with np.load(p,allow_pickle=False) as a:
                xy=a['xy'].copy();D=a['D_model'].copy()
        except Exception as exc:
            failures.append(dict(key=e['key'],reason='Unreadable/incomplete output',error=repr(exc)));continue
        key=e['key']
        ref=refs[(fold_of[key],key)]
        assert xy.shape==ref['xy'].shape
        ok=np.isfinite(xy).all(1)&np.isfinite(ref['xy']).all(1)
        maxmatch=float(np.max(np.linalg.norm(xy[ok]-ref['xy'][ok],axis=1))) if ok.any() else None
        assert maxmatch is not None and maxmatch<1e-6,(ds,key,maxmatch)
        if D.shape!=(len(xy),):
            failures.append(dict(key=key,reason='Prediction corner count mismatch'));continue
        frames.append(dict(key=key,fold=fold_of[key],D=D,xy=xy,w=e['shape'][2],h=e['shape'][1]))
    if len(frames)<8:
        return [],[],dict(dataset=ds,status='insufficient_outputs',frames=len(frames),failures=failures)
    rows,fits,skipped_folds=[],[],[]
    by_key={f['key']:f for f in frames}
    for model in mm:
        fold=model['fold']
        train=[by_key[k] for k in model['train_keys'] if k in by_key]
        test=[by_key[k] for k in model['test_keys'] if k in by_key]
        assert not set(f['key'] for f in train)&set(f['key'] for f in test)
        if not test or len(train)<5:
            skipped_folds.append(dict(fold=fold,n_train_frames=len(train),n_test_frames=len(test),
                test_keys=[f['key'] for f in test],
                reason='No available test input' if not test else 'Fewer than five available training frames'))
            continue
        Dtr=np.concatenate([f['D'] for f in train]);xytr=np.concatenate([f['xy'] for f in train])
        bxtr=np.concatenate([bid(f['xy'],f['w'],f['h'])[0] for f in train])
        bytr=np.concatenate([bid(f['xy'],f['w'],f['h'])[1] for f in train])
        for tr,refcol in [('pnp','pnp_z'),('sl','sl_z')]:
            ztr=np.concatenate([refs[(fold,f['key'])][refcol] for f in train])
            validtr=np.concatenate([refs[(fold,f['key'])]['valid_mask'] for f in train])
            if tr=='sl':ztr=np.where(validtr,ztr,np.nan)
            raw_ac=fit_curve(ztr,Dtr)
            off,field_ac=fit_field(ztr,Dtr,xytr,frames[0]['w'],frames[0]['h'],blocks=(bxtr,bytr))
            train_positive=np.isfinite(ztr)&(ztr>0)&np.isfinite(Dtr)
            cell_counts=np.bincount((bxtr*3+bytr)[train_positive],minlength=12).reshape(4,3)
            fits.append(dict(dataset=ds,fold=fold,train_ref=tr,raw_ac=raw_ac,field_ac=field_ac,
                             off=off,train_keys=[f['key'] for f in train],test_keys=[f['key'] for f in test],
                             n_train_finite=int(train_positive.sum()),field_train_cell_corner_count=cell_counts,
                             n_field_supported_cells=int((cell_counts>=10).sum()),
                             n_train_frames=len(train),n_test_frames=len(test)))
            for f in test:
                bx,by=bid(f['xy'],f['w'],f['h']);ref=refs[(fold,f['key'])]
                predictions={}
                for state,dd,ac in [('raw',f['D'],raw_ac),('dspace',f['D']-off[bx,by],field_ac)]:
                    a,c=ac
                    with np.errstate(divide='ignore',invalid='ignore'):zp=a/(dd-c)
                    zp[(zp<=0)|~np.isfinite(zp)]=np.nan
                    predictions[state]=zp
                common=np.isfinite(predictions['raw'])&np.isfinite(predictions['dspace'])&np.isfinite(ref['pnp_z'])&np.isfinite(ref['sl_z'])&(ref['pnp_z']>0)&(ref['sl_z']>0)&ref['valid_mask']&np.isfinite(f['xy']).all(1)
                if evaluation_dir is not None:
                    target=evaluation_dir/'per_point'/ds/(f['key'].replace('/','__')+'__'+tr+'.npz')
                    target.parent.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(target,xy=f['xy'],D_model=f['D'],
                                        pnp_z=ref['pnp_z'],sl_z=ref['sl_z'],valid_sl=ref['valid_mask'],
                                        z_raw=predictions['raw'],z_dspace=predictions['dspace'],common_mask=common)
                for ev,col in [('pnp','pnp_z'),('sl','sl_z')]:
                    for state,zp in predictions.items():
                        err=zp-ref[col];world_ref=np.isfinite(ref[col])&(ref[col]>0)
                        ref_ok=world_ref&np.isfinite(f['xy']).all(1)
                        if ev=='sl':ref_ok&=ref['valid_mask']
                        own=np.isfinite(zp)&ref_ok
                        rows.append(dict(dataset=ds,key=f['key'],fold=fold,state=state,train_ref=tr,eval_ref=ev,
                                         n_ref=int(ref_ok.sum()),n_world_reference=int(world_ref.sum()),
                                         n_unobserved_xy=int((world_ref&~np.isfinite(f['xy']).all(1)).sum()),
                                         n_model_finite=int(np.isfinite(f['D']).sum()),
                                         n_common=int(common.sum()),n_state_finite=int(own.sum()),
                                         n_common_field_supported=int((common&(cell_counts[bx,by]>=10)).sum()),
                                         n_ref_field_supported=int((ref_ok&(cell_counts[bx,by]>=10)).sum()),
                                         common_mae=float(np.mean(abs(err[common]))) if common.any() else None,
                                         state_mae=float(np.mean(abs(err[own]))) if own.any() else None,
                                         common_bias=float(np.mean(err[common])) if common.any() else None,
                                         state_bias=float(np.mean(err[own])) if own.any() else None,
                                         state_p95_abs=float(np.percentile(abs(err[own]),95)) if own.any() else None,
                                         state_max_abs=float(np.max(abs(err[own]))) if own.any() else None,
                                         invalid_inverse=int((ref_ok&np.isfinite(f['D'])&~np.isfinite(zp)).sum()),
                                         missing_model_disparity=int((ref_ok&~np.isfinite(f['D'])).sum()),
                                         mean_ref_z=float(np.mean(ref[col][ref_ok])) if ref_ok.any() else None))
    evaluated_keys={r['key'] for r in rows}
    unscored=sorted(set(by_key)-evaluated_keys)
    status=('complete_outputs_partial_fold_evaluation' if unscored else 'complete') if any(r['n_common']>0 for r in rows) else 'outputs_present_no_common_valid_depth'
    return rows,fits,dict(dataset=ds,status=status,frames=len(frames),requested=len(entries),
                          frames_evaluated=len(evaluated_keys),unscored_frames=unscored,skipped_folds=skipped_folds,
                          nominal_conflict_or_duplicate_branch=ds in CONFLICTS,
                          reference_chain_sanity_mm=sanity,max_coordinate_match_px=0.,failures=failures,
                          frames_with_any_finite_model_D=sum(np.isfinite(f['D']).any() for f in frames),
                          source_shapes=sorted(set((f['h'],f['w']) for f in frames)))


def evaluate(out,prediction_subdir='predictions',report_subdir=None,datasets=None):
    eval_out=out/report_subdir if report_subdir else out
    eval_out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((out/'inputs/manifest.json').read_text(encoding='utf-8'))
    anchor=out/prediction_subdir/'20251222/checkerboard__00002.npz'
    if anchor.exists():
        old=RUNS_ROOT / 'calibration/20261002_model_2x2_column/npz_prefield/checkerboard_00002_data.npz'
        a=np.load(anchor)['pred_disp'];b=np.load(old)['pred_disp']
        dump(eval_out/'inference_anchor.json',dict(shape=list(a.shape),max_abs_diff=float(np.max(abs(a-b))),
                                             old_output=str(old),new_output=str(anchor)))
    names=sorted(set(e['dataset'] for e in manifest['entries']) & set(datasets)) if datasets else sorted(set(e['dataset'] for e in manifest['entries']))
    rows,fits,statuses=[],[],[]
    for ds in names:
        try:
            rr,ff,ss=evaluate_dataset(ds,[e for e in manifest['entries'] if e['dataset']==ds],out,prediction_subdir,eval_out)
        except Exception as exc:
            rr,ff,ss=[],[],dict(dataset=ds,status='evaluation_failed',error=repr(exc))
        rows+=rr;fits+=ff;statuses.append(ss)
        print('evaluated',ds,ss,flush=True)
    df=pd.DataFrame(rows);df.to_csv(eval_out/'per_frame.csv',index=False)
    dump(eval_out/'fits.json',fits)
    summaries=[]
    for (ds,tr,ev),g in df.groupby(['dataset','train_ref','eval_ref']) if len(df) else []:
        p=g.pivot(index='key',columns='state',values='common_mae').dropna()
        delta=p.dspace-p.raw
        if not len(delta):
            summaries.append(dict(dataset=ds,train_ref=tr,eval_ref=ev,n=0,status='no_common_valid_depth'))
            continue
        summaries.append(dict(dataset=ds,train_ref=tr,eval_ref=ev,n=len(p),raw_mae=float(p.raw.mean()),
                               dspace_mae=float(p.dspace.mean()),wins=int((delta<0).sum()),
                               median_delta=float(delta.median()),wilcoxon=float(wilcoxon(delta).pvalue) if np.any(delta) else 1.,
                               mean_delta=float(delta.mean()),losses=int((delta>0).sum()),
                               worst_regression_mm=float(delta.max()),best_improvement_mm=float(delta.min()),
                               common_points=int(g[g.state=='raw'].n_common.sum()),
                               common_points_field_supported=int(g[g.state=='raw'].n_common_field_supported.sum()),
                               requested_points=int(g[g.state=='raw'].n_ref.sum()),
                               raw_state_mae=float(g[g.state=='raw'].state_mae.mean()),
                               dspace_state_mae=float(g[g.state=='dspace'].state_mae.mean()),
                               raw_invalid_inverse=int(g[g.state=='raw'].invalid_inverse.sum()),
                               dspace_invalid_inverse=int(g[g.state=='dspace'].invalid_inverse.sum()),
                               raw_max_frame_mae=float(g[g.state=='raw'].state_mae.max()),
                               dspace_max_frame_mae=float(g[g.state=='dspace'].state_mae.max())))
    pd.DataFrame(summaries).to_csv(eval_out/'model_summary.csv',index=False)
    requested_entries=[e for e in manifest['entries'] if e['dataset'] in names]
    counts=dict(input_manifest_frames=len(manifest['entries']),requested_datasets=len(names),requested_frames=len(requested_entries),
                requested_nonconflict_datasets=sum(ds not in CONFLICTS for ds in names),
                requested_nonconflict_frames=sum(e['dataset'] not in CONFLICTS for e in requested_entries),
                outputs_readable=sum(s.get('frames',0) for s in statuses),
                frames_with_any_finite_model_D=sum(s.get('frames_with_any_finite_model_D',0) for s in statuses),
                datasets_with_common_valid_depth=sum(s['status'] in ['complete','complete_outputs_partial_fold_evaluation'] for s in statuses),
                frames_evaluated_any_fold=sum(s.get('frames_evaluated',0) for s in statuses),
                frames_unscored_due_to_fold_requirements=sum(len(s.get('unscored_frames',[])) for s in statuses),
                skipped_fold_count=sum(len(s.get('skipped_folds',[])) for s in statuses),
                output_missing_or_unreadable=sum(len(s.get('failures',[])) for s in statuses),
                evaluated_frame_state_reference_rows=len(df))
    policy='stack_p999' if prediction_subdir=='predictions_p999' else 'loader_saved'
    intensity_policy=('One joint p99.9 factor from all finite pixels of all nine input views; divide and clip to [0,1]; eligible high-value float inputs only; no per-view normalization.'
                      if policy=='stack_p999' else 'Original RealMetaDataset integer dtype-max division; saved float units preserved; nonfinite pixels zeroed.')
    dump(eval_out/'summary.json',dict(protocol='V6 backup src/version_4 last.ckpt; original nine input views; named intensity policy; native resolution with right/bottom reflect pad to multiple32 followed by only unpadding; archived named outer folds with training-only K/T/A/C and scalar 4x3 output field. No image-field model inference.',
                                reference_scheme=REFERENCE_SCHEME,
                                intensity_branch=policy,intensity_policy=intensity_policy,
                                prediction_subdir=prediction_subdir,
                                counts=counts,
                                datasets=statuses,results=summaries,
                                limits=['Missing/failed inference is reported, not filled with a different model.',
                                        'Model and LK/corner protocols can differ in angular views; compare common sources/masks explicitly.',
                                        'Scale-conflict batches remain diagnostic; PnP/SL are references, not independent truth.',
                                        'Saved float units and a joint-stack normalization are separate named input policies; their performance difference does not diagnose physical camera quality or isolated network capacity.']))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','evaluate'])
    ap.add_argument('--out',type=Path,default=OUT);ap.add_argument('--datasets',nargs='*');ap.add_argument('--pilot',action='store_true')
    ap.add_argument('--prediction-subdir',default='predictions');ap.add_argument('--report-subdir')
    ap.add_argument('--reference-scheme',choices=['interleaved5','depth3'],default='interleaved5')
    args=ap.parse_args()
    global REFERENCE_SCHEME
    REFERENCE_SCHEME=args.reference_scheme
    if args.action=='prepare' and REFERENCE_SCHEME!='interleaved5':
        ap.error('prepare uses the interleaved5 source roster; depth3 only re-evaluates the same cached predictions.')
    if args.action=='prepare':prepare(args.out,args.datasets,args.pilot)
    else:evaluate(args.out,args.prediction_subdir,args.report_subdir,args.datasets)


if __name__=='__main__':main()
