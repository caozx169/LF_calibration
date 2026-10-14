"""E35: bounded read-only Ubuntu session inventory and offline calibration checks.

Only the 21 sessions already named in coverage_matrix are inspected. Remote
Python runs from stdin with -B; all persistent outputs belong to this local tmp.
"""
from __future__ import annotations

from configs.contracts import resolve_runtime_path

from configs.contracts import RUNS_ROOT
import argparse
import base64
import io
import json
import subprocess
import sys
import importlib.util
import hashlib
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon

REPO=Path(__file__).resolve().parents[3]
OUT=RUNS_ROOT / 'calibration/20261009_deploy_remaining_sessions'
REMOTE='/home/caozx/LFdisp_deploy'
PYTHON='/home/caozx/miniconda3/envs/lfdisp/bin/python'
E28=RUNS_ROOT / 'calibration/20261009_deploy_history_validation'
import scripts.calibration_validation.common.deploy_history_validation as H
from scripts.calibration_validation.common.validate_pnp_sl_reference import dump,pnp


def ssh_python(code,timeout=180):
    p=subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=15','Ubuntu',PYTHON,'-B','-'],
                     input=code,encoding='utf-8',capture_output=True,timeout=timeout,check=True)
    return json.loads(p.stdout)


def session_roster():
    return json.loads((REPO/'docs/calibration/coverage_matrix.json').read_text(encoding='utf-8'))['ubuntu_session_reconciliation']


def discover(out):
    names=[r['session_id'] for r in session_roster()]
    assert len(names)==len(set(names))==21
    existing={v[0] for v in H.ASSETS.values()}
    code=r'''
import json,hashlib
from pathlib import Path
import scipy.io as sio
ROOT=Path(REMOTE_ROOT)
NAMES=SESSION_NAMES
EXISTING=EXISTING_NAMES
records=[]
for name in NAMES:
 root=ROOT/'data/sessions'/name
 rec={'session_id':name,'path':str(root),'exists':root.is_dir(),'covered_e28':name in EXISTING,'files':[]}
 if not root.is_dir():records.append(rec);continue
 raw=root/'raw'
 rec['raw_file_counts']={s:sum(1 for _ in raw.glob('*'+s)) for s in ['.json','.tif','.npy','.png']}
 if name in EXISTING:
  records.append(rec);continue
 for f in sorted(root.rglob('*')):
  if not f.is_file() or f.suffix.lower() not in ['.json','.mat','.npz','.csv','.txt']:continue
  if 'raw' in f.relative_to(root).parts and f.name!='session.json':continue
  size=f.stat().st_size
  row={'path':str(f),'relative':str(f.relative_to(root)),'bytes':size,'mtime_ns':f.stat().st_mtime_ns}
  try:
   if f.suffix=='.mat':row['variables']=[{'name':n,'shape':list(sh),'dtype':d} for n,sh,d in sio.whosmat(f)]
   if f.suffix=='.json' and size<30_000_000:
    j=json.loads(f.read_text())
    if isinstance(j,dict):
     row['keys']=list(j)
     row['lists']={k:{'length':len(v),'first_keys':list(v[0]) if v and isinstance(v[0],dict) else None} for k,v in j.items() if isinstance(v,list)}
    else:row['json_type']=str(type(j));row['length']=len(j) if isinstance(j,list) else None
   if f.suffix in ['.csv','.txt'] and size<200_000:
    row['head']=f.read_text(errors='replace')[:1200]
  except Exception as e:row['error']=repr(e)
  rec['files'].append(row)
 records.append(rec)
print(json.dumps({'scope':'21 explicitly named sessions only; 5 E28 sessions stat-only','sessions':records}))
'''.replace('REMOTE_ROOT',repr(REMOTE)).replace('SESSION_NAMES',repr(names)).replace('EXISTING_NAMES',repr(list(existing)))
    result=ssh_python(code,timeout=240)
    dump(out/'remote_inventory.json',result)
    rows=[dict(session_id=r['session_id'],**f) for r in result['sessions'] for f in r['files']]
    pd.DataFrame(rows).to_csv(out/'remote_asset_inventory.csv',index=False)
    return result


def fetch_paths(paths,out):
    paths=sorted(set(paths))
    code=r'''
import json,base64,hashlib
from pathlib import Path
rows=[]
for source in SOURCE_PATHS:
 p=Path(source)
 if not p.is_file():rows.append({'path':source,'exists':False});continue
 data=p.read_bytes()
 rows.append({'path':source,'exists':True,'bytes':len(data),'mtime_ns':p.stat().st_mtime_ns,
              'sha256':hashlib.sha256(data).hexdigest(),'data_b64':base64.b64encode(data).decode()})
print(json.dumps(rows))
'''.replace('SOURCE_PATHS',repr(paths))
    result=ssh_python(code,timeout=240)
    for r in result:
        if not r['exists']:continue
        relative=Path(r['path']).relative_to(Path(REMOTE))
        target=out/'sources'/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(base64.b64decode(r.pop('data_b64')))
        r['local']=str(target)
    return result


def fetch(out):
    inv=json.loads((out/'remote_inventory.json').read_text(encoding='utf-8'))
    wanted=[]
    for s in inv['sessions']:
        for f in s['files']:
            suf=Path(f['path']).suffix
            if (suf=='.json' and f['bytes']<5_000_000) or (suf=='.csv' and f['bytes']<3_000_000) or any(
                    v['name']=='impts2d_valid' for v in f.get('variables',[])):
                wanted.append(f['path'])
    fam=json.loads((REPO/'docs/calibration/audits/20260925/family_evidence/deploy_families.json').read_text(encoding='utf-8'))
    names={s['session_id'] for s in inv['sessions'] if not s['covered_e28']}
    for f in fam['families']:
        if f['session'] not in names:continue
        for key in ['K','handeye','geometrycoef','geometrycoef_field']:
            p=f.get(key)
            if p and p.endswith('.json'):wanted.append(REMOTE+'/'+p)
    rows=fetch_paths(wanted,out)
    dump(out/'fetch_manifest.json',rows)
    return rows


def fetch_followup(out):
    inv=json.loads((out/'remote_inventory.json').read_text(encoding='utf-8'))
    names=[r['session_id'] for r in inv['sessions'] if not r['covered_e28']]
    code=r'''
import json
from pathlib import Path
from PIL import Image
rows=[]
for name in SESSION_NAMES:
 root=Path(REMOTE_ROOT)/'data/sessions'/name
 images=[]
 for f in sorted(root.rglob('*.png')):
  if 'raw' in f.relative_to(root).parts:continue
  if 'center' not in f.name:continue
  with Image.open(f) as im:shape=[im.height,im.width]
  images.append({'path':str(f),'shape_hw':shape,'bytes':f.stat().st_size})
 rows.append({'session_id':name,'center_images':images})
print(json.dumps(rows))
'''.replace('SESSION_NAMES',repr(names)).replace('REMOTE_ROOT',repr(REMOTE))
    images=ssh_python(code)
    dump(out/'center_image_inventory.json',images)
    wanted=[]
    for f in (out/'sources').rglob('*.json'):
        j=json.loads(f.read_text(encoding='utf-8'))
        if isinstance(j,dict) and isinstance(j.get('detections_json'),str):
            p=j['detections_json']
            if p.startswith(REMOTE+'/assets/') and not (out/'sources'/Path(p).relative_to(REMOTE)).exists():wanted.append(p)
        if isinstance(j,dict) and isinstance(j.get('observations'),dict):
            p=j['observations'].get('csv')
            if isinstance(p,str) and p.startswith(REMOTE+'/assets/') and not (out/'sources'/Path(p).relative_to(REMOTE)).exists():wanted.append(p)
    # Existing derived center images need no optics re-extraction or capture.
    for r in images:
        if r['session_id'] in ['flexiv_lf_checkerboard_corrected_20260824','flexiv_xy_checkerboard_fov_yaw_20260825',
                               'flexiv_xyz_checkerboard_scan_20260825_163029','20260625_handeye_v2']:
            wanted.extend(i['path'] for i in r['center_images'] if i['shape_hw']==[768,1024])
    rows=fetch_paths(wanted,out)
    dump(out/'fetch_followup_manifest.json',rows)
    return images,rows


def raw_identity(out):
    names=['20260620_handeye_v1','flexiv_handeye_replay_20260824_210626','flexiv_lf_checkerboard_corrected_20260824']
    code=r'''
import json,hashlib
from pathlib import Path
rows=[]
for name in SESSION_NAMES:
 root=Path(REMOTE_ROOT)/'data/sessions'/name
 session=json.loads((root/'session.json').read_text())
 for frame in session['frames']:
  image=root/frame['image'];meta=root/frame['metadata']
  digest=hashlib.sha256()
  with image.open('rb') as f:
   for chunk in iter(lambda:f.read(4*1024*1024),b''):digest.update(chunk)
  rows.append({'session_id':name,'frame_id':frame['frame_id'],'raw_image':str(image),
               'bytes':image.stat().st_size,'sha256':digest.hexdigest(),'metadata_path':str(meta),
               'session_frame':frame,'metadata':json.loads(meta.read_text())})
print(json.dumps(rows))
'''.replace('SESSION_NAMES',repr(names)).replace('REMOTE_ROOT',repr(REMOTE))
    rows=ssh_python(code,timeout=240)
    groups={}
    for r in rows:groups.setdefault(r['sha256'],[]).append(r['frame_id'])
    result=dict(records=rows,source_paths=len(rows),unique_raw_byte_hashes=len(groups),
                duplicate_byte_groups=[v for v in groups.values() if len(v)>1],
                boundary='Distinct retained raw bytes rule out exact file copies in this roster; they do not establish independent optical states, target identities, or metric references.')
    dump(out/'raw_source_identity.json',result)
    pd.DataFrame([{k:v for k,v in r.items() if k not in ['session_frame','metadata']} for r in rows]).to_csv(out/'raw_source_identity.csv',index=False)
    return result


DETECTIONS={
 '20260620_handeye_v1':('data/sessions/20260620_handeye_v1/derived/handeye_branch_resolved_20260710/center_handeye_detections.json',
                       'data/sessions/20260620_handeye_v1/derived/handeye_branch_resolved_20260710/center_handeye_result.json'),
 'calib_checker_20260701_153457':('data/sessions/calib_checker_20260701_153457/derived/handeye_branch_resolved_20260710/center_handeye_detections.json',
                                'data/sessions/calib_checker_20260701_153457/derived/handeye_branch_resolved_20260710/center_handeye_result.json'),
 'flexiv_handeye_recalib_20260812_205600':('data/sessions/flexiv_handeye_recalib_20260812_205600/derived/handeye/center_handeye_detections_flexiv_recalib_20260812.json',
                                       'data/sessions/flexiv_handeye_recalib_20260812_205600/derived/handeye/center_handeye_result_flexiv_recalib_20260812.json'),
 'flexiv_handeye_replay_20260824_210626':('assets/rigs/20260526_2/handeye/center_handeye_detections_flexiv_recalib_20260824.json',
                                      'assets/rigs/20260526_2/handeye/center_handeye_result_flexiv_recalib_20260824.json'),
}


def read_source(out,relative):
    return json.loads((out/'sources'/relative).read_text(encoding='utf-8'))


def board_points(cb):
    return np.c_[np.tile(np.arange(cb['cols']),cb['rows']),np.repeat(np.arange(cb['rows']),cb['cols']),
                 np.zeros(cb['rows']*cb['cols'])]*cb['square_mm']


def load_centers(out,name):
    det_path,result_path=DETECTIONS[name]
    det=read_source(out,det_path);result=read_source(out,result_path)
    cb=det['checkerboard'];board=board_points(cb);frames=[];rejected=[]
    for i,s in enumerate(det['samples']):
        xy=np.asarray(s['corners'],float)
        if xy.shape!=(len(board),2) or not np.isfinite(xy).all():
            rejected.append(dict(index=i,reason='not a full finite corner grid'));continue
        frames.append(dict(key=Path(s['raw_image']).stem,xy=xy,fold=i%5,source_sample_index=i,raw_image=s['raw_image']))
    assert len({f['key'] for f in frames})==len(frames)
    return dict(name=name,board=board,checkerboard=cb,frames=frames,size=result['center_view']['image_size'],
                source=det_path,stored_result=result_path,stored_K=np.asarray(result['camera_intrinsics']['camera_matrix']),
                stored_D=np.asarray(result['camera_intrinsics']['dist_coeffs']),pixel_base=0,
                binding='OpenCV corners and row object grid in snapshotted checkerboard.py/handeye solver; no +1 conversion',
                rejected=rejected)


def detect_centers(out):
    source=out/'sources/src/lfdisp/calibration/checkerboard.py'
    spec=importlib.util.spec_from_file_location('e35_source_checkerboard',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    manifest=json.loads((out/'center_image_inventory.json').read_text(encoding='utf-8'))
    results=[]
    for name in ['20260625_handeye_v2','flexiv_lf_checkerboard_corrected_20260824']:
        dest=out/name/'redetection.json';dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():results.append(json.loads(dest.read_text(encoding='utf-8')));continue
        session=read_source(out,'data/sessions/'+name+'/session.json');cb=session['checkerboard']
        samples=[]
        for im in next(r for r in manifest if r['session_id']==name)['center_images']:
            local=out/'sources'/Path(im['path']).relative_to(REMOTE)
            image=cv2.imread(str(local),cv2.IMREAD_GRAYSCALE)
            if image is None:raise ValueError(str(local))
            candidates=[f for f in session['frames'] if Path(im['path']).stem in
                        [Path(f['image']).stem+'_center',name+'_'+Path(f['image']).stem+'_center']]
            assert len(candidates)==1,(name,im['path'])
            frame=candidates[0]
            ok,xy=module.detect_checkerboard(image,cb['cols'],cb['rows'])
            samples.append(dict(key=Path(frame['image']).stem,frame_index=frame['frame_index'],raw_image=frame['image'],
                                image=im['path'],detected=bool(ok),corners=xy.reshape(-1,2).tolist() if ok else None))
            print('redetect',name,frame['frame_index'],bool(ok),flush=True)
        rec=dict(name=name,source='existing derived center PNGs; original checkerboard detector snapshot',
                 nominal_checkerboard=cb,pixel_base=0,requested=len(samples),detected=sum(s['detected'] for s in samples),samples=samples)
        dump(dest,rec);results.append(rec)
    return results


def load_redetected(out,name):
    rec=json.loads((out/name/'redetection.json').read_text(encoding='utf-8'))
    cb=rec['nominal_checkerboard'];frames=[]
    for i,s in enumerate(rec['samples']):
        if not s['detected']:continue
        frames.append(dict(key=s['key'],xy=np.asarray(s['corners'],float),fold=s['frame_index']%5,
                           raw_image=s['raw_image'],source_image=s['image']))
    data=dict(name=name,board=board_points(cb),checkerboard=cb,frames=frames,size=[1024,768],
                source=str(out/name/'redetection.json'),pixel_base=0,
                binding='named derived center PNG paired to session frame image by exact basename; snapshotted OpenCV detector',
                rejected=[s['key'] for s in rec['samples'] if not s['detected']])
    if name=='flexiv_lf_checkerboard_corrected_20260824':
        j=read_source(out,'data/sessions/'+name+'/derived/lf_disp_depth_cross5/lf_disp_depth_result.json')
        data.update(stored_K=np.asarray(j['intrinsics']['camera_matrix']),stored_D=np.asarray(j['intrinsics']['dist_coeffs']))
    return data


def center_folds(data,out):
    rows=[];models=[];frames=data['frames'];board=data['board'];name=data['name']
    if len(frames)<8:return dict(name=name,status='insufficient_bound_center_frames',frames=len(frames))
    for model in ['radial2','radial2_tangential']:
        for fold in range(5):
            train=[f for f in frames if f['fold']!=fold];test=[f for f in frames if f['fold']==fold]
            assert not {f['key'] for f in train}&{f['key'] for f in test}
            flags=cv2.CALIB_FIX_K3|cv2.CALIB_USE_LU
            if model=='radial2':flags|=cv2.CALIB_ZERO_TANGENT_DIST
            rms,K,D,_,_=cv2.calibrateCamera([board.astype(np.float32)]*len(train),
                [f['xy'].astype(np.float32) for f in train],tuple(data['size']),None,None,flags=flags,
                criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,100,1e-10))
            models.append(dict(model=model,fold=fold,train_keys=[f['key'] for f in train],test_keys=[f['key'] for f in test],
                               K=K,D=D.ravel(),train_rms_px=rms))
            for f in test:
                pose=pnp(board,f['xy'],K,D)
                rows.append(dict(session=name,key=f['key'],fold=fold,model=model,conditional_reprojection_rms_px=pose['rms'],
                                 points=len(f['xy']),zbar_mm=float(np.mean(pose['xyz'][:,2]))))
    dest=out/name;dest.mkdir(parents=True,exist_ok=True)
    dump(dest/'center_models.json',models);pd.DataFrame(rows).to_csv(dest/'center_per_frame.csv',index=False)
    summary=[]
    for model in ['radial2','radial2_tangential']:
        rr=[r for r in rows if r['model']==model];mm=[r for r in models if r['model']==model]
        fx=np.asarray([m['K'][0,0] for m in mm]);cx=np.asarray([m['K'][0,2] for m in mm]);cy=np.asarray([m['K'][1,2] for m in mm])
        summary.append(dict(model=model,n=len(rr),mean_rms_px=float(np.mean([r['conditional_reprojection_rms_px'] for r in rr])),
                            median_rms_px=float(np.median([r['conditional_reprojection_rms_px'] for r in rr])),
                            p95_rms_px=float(np.percentile([r['conditional_reprojection_rms_px'] for r in rr],95)),
                            fx_median=float(np.median(fx)),fx_fold_cv=float(np.std(fx)/np.mean(fx)),
                            cx_median=float(np.median(cx)),cx_fold_std=float(np.std(cx)),cy_median=float(np.median(cy)),cy_fold_std=float(np.std(cy))))
    rec=dict(name=name,status='center_folds_complete',frames=len(frames),source=data['source'],pixel_base=data['pixel_base'],
             binding=data['binding'],checkerboard=data['checkerboard'],size=data['size'],models=summary,
             boundary='Whole-image train-only K/D; each held-out pose fitted to all its own corners. Conditional reprojection, not independent depth or physical K accuracy.')
    if 'stored_K' in data:
        normals=[];depths=[]
        for f in frames:
            ok,rv,tv=cv2.solvePnP(board.astype(np.float64),f['xy'],data['stored_K'],data['stored_D'],flags=cv2.SOLVEPNP_ITERATIVE)
            assert ok
            normals.append(cv2.Rodrigues(rv)[0][:,2]);depths.append(float(tv[2,0]))
        normals=np.asarray(normals)
        rec['coverage_under_saved_K_diagnostic']=dict(
            max_pairwise_normal_angle_deg=float(np.rad2deg(np.arccos(np.clip(normals@normals.T,-1,1))).max()),
            pose_tz_range_mm=[min(depths),max(depths)],
            center_xy_range_px=np.ptp(np.asarray([f['xy'].mean(0) for f in frames]),axis=0).tolist(),
            boundary='Saved K only characterizes the input pose range, not a new held-out depth score or physical truth.')
    dump(dest/'center_summary.json',rec)
    return rec


GEOMETRY={
 '0620_cross9_raw':('20260620_handeye_v1','data/sessions/20260620_handeye_v1/derived/legacy_migrated/lf_disp_depth_calibration_prefield/lf_disp_depth_result_prefield.json',
                  'data/sessions/20260620_handeye_v1/derived/legacy_migrated/lf_disp_depth_calibration_prefield/lf_disp_depth_observations.csv'),
 '0824_replay_cross9_raw':('flexiv_handeye_replay_20260824_210626','assets/rigs/20260526_2/lf_geometry/lf_disp_depth_result_handeye20260824_prefield.json',
                        'assets/rigs/20260526_2/lf_geometry/lf_disp_depth_observations.csv'),
 '0824_corrected_cross9_raw':('flexiv_lf_checkerboard_corrected_20260824','data/sessions/flexiv_lf_checkerboard_corrected_20260824/derived/lf_disp_depth_cross5/lf_disp_depth_result.json',
                           'data/sessions/flexiv_lf_checkerboard_corrected_20260824/derived/lf_disp_depth_cross5/lf_disp_depth_observations.csv'),
 '0824_corrected_cross9_priorfield':('flexiv_lf_checkerboard_corrected_20260824','data/sessions/flexiv_lf_checkerboard_corrected_20260824/derived/lf_disp_depth_cross5_fieldpnp_20260812/lf_disp_depth_result.json',
                                  'data/sessions/flexiv_lf_checkerboard_corrected_20260824/derived/lf_disp_depth_cross5_fieldpnp_20260812/lf_disp_depth_observations.csv'),
}


def migration_map(out):
    j=read_source(out,'data/sessions/20260620_handeye_v1/session.json')
    return {Path(f['original']['image']).name:Path(f['image']).stem for f in j['frames']}


def load_circle37(out):
    name='20260620_handeye_v1';data=load_centers(out,name)
    path=out/'sources/data/sessions'/name/'derived/legacy_migrated/field_offset_calibration_pnp/field_calibration_pnp.mat'
    a=sio.loadmat(path,simplify_cells=True);im=a['impts2d_valid'];uv=a['uv_offsets'].astype(float)
    dd,center=H.compute_disparity(im,uv);nd=a['norm_disparitys'].reshape(len(uv),-1).T
    valid=a['norm_disparitys_valid'].reshape(len(uv),-1).T.astype(bool)
    good=valid&np.isfinite(dd);anchor=float(np.max(abs(dd[good]-nd[good])));assert anchor<1e-10
    dd[~valid]=np.nan
    files=np.atleast_1d(a['valid_files_path']).tolist();N=len(data['board']);assert len(im)==len(files)*N
    mig=migration_map(out);bykey={f['key']:f for f in data['frames']};frames=[];bindings=[]
    for i,file in enumerate(files):
        key=mig[Path(file).name];f=bykey[key]
        current=im[i*N:(i+1)*N,:,center];cost=np.linalg.norm(f['xy'][:,None]-current[None,:],axis=-1)
        ri,ci=linear_sum_assignment(cost);assert np.array_equal(ri,np.arange(N))
        maximum=float(cost[ri,ci].max());assert maximum<.1,(key,maximum)
        frames.append(dict(f,D=dd[i*N:(i+1)*N][ci]))
        bindings.append(dict(key=key,source_file=file,max_within_frame_coordinate_match_px=maximum,
                             reordered_corners=int(np.sum(ci!=np.arange(N)))))
    data.update(name='0620_circle37_raw',frames=frames,uv=uv,center=center,
                source=str(path),disparity_anchor=anchor,frame_binding=bindings,
                historical_selection='Saved valid_files_path, with no use of depths_valid or old residual masks')
    return data


def load_csv_geometry(out,protocol):
    name,jp,cp=GEOMETRY[protocol]
    data=load_centers(out,name) if name in DETECTIONS else load_redetected(out,name)
    j=read_source(out,jp);df=pd.read_csv(out/'sources'/cp)
    uv=np.asarray(j['preprocess']['view_offsets_dv_du'],float);center=int(np.flatnonzero((uv==0).all(1))[0])
    assert len(uv)==9 and set(df.view_index)==set(range(9))-{center}
    den=df.dv.to_numpy()**2+df.du.to_numpy()**2
    reconstructed=(df.dx_px.to_numpy()*df.du.to_numpy()+df.dy_px.to_numpy()*df.dv.to_numpy())/den
    anchor=float(np.max(abs(reconstructed-df.observed_norm_shift)));sign_anchor=float(np.max(abs(df.model_disparity+df.observed_norm_shift)))
    assert anchor<1e-10 and sign_anchor<1e-10
    N=len(data['board']);bykey={f['key']:f for f in data['frames']};bindings=[];frames=[]
    if name=='20260620_handeye_v1':
        mig=migration_map(out)
        old=read_source(out,'data/sessions/20260620_handeye_v1/derived/legacy_migrated/root_files/center_handeye_detections.json')
        oldxy={Path(s['raw_image']).name:np.asarray(s['corners'],float) for s in old['samples']}
    K=np.asarray(j['intrinsics']['camera_matrix']);dist=np.asarray(j['intrinsics']['dist_coeffs'])
    for raw,g in df.groupby('raw_image',sort=False):
        key=mig[Path(raw).name] if name=='20260620_handeye_v1' else Path(raw).stem
        f=bykey[key]
        assert not g.duplicated(['corner_index','view_index']).any()
        assert set(g.corner_index)==set(range(N))
        d=np.full((N,len(uv)),np.nan)
        ids=g.corner_index.to_numpy(int);vi=g.view_index.to_numpy(int)
        assert np.array_equal(uv[vi,0],g.dv.to_numpy()) and np.array_equal(uv[vi,1],g.du.to_numpy())
        d[ids,vi]=g.observed_norm_shift.to_numpy()
        reported_z=g.groupby('corner_index').depth_mm.median().sort_index().to_numpy()
        ci=np.arange(N);coordinate_match=None
        if name=='20260620_handeye_v1':
            current=oldxy[Path(raw).name];cost=np.linalg.norm(f['xy'][:,None]-current[None,:],axis=-1)
            ri,ci=linear_sum_assignment(cost);coordinate_match=float(cost[ri,ci].max());assert coordinate_match<.1
        d=d[ci];reported_z=reported_z[ci]
        # Stored plane depths are only an ID/order fingerprint, never new fit/evaluation targets.
        z0=pnp(data['board'],f['xy'],K,dist)['xyz'][:,2]
        depth_match=float(np.max(abs(reported_z-z0)))
        # A previous image-domain field leaves its zero-offset center unchanged.
        assert depth_match<.1,(protocol,key,depth_match)
        frames.append(dict(f,D=d))
        bindings.append(dict(key=key,raw_image=raw,n_observations=len(g),
                             reordered_corners=int(np.sum(ci!=np.arange(N))),coordinate_match_px=coordinate_match,
                             stored_plane_identity_max_depth_diff_mm=depth_match,
                             binding='CSV raw_image+corner_index+view_index; identical OpenCV center recipe/source detections; saved plane is identity-only'))
    data.update(name=protocol,frames=frames,uv=uv,center=center,source=cp,
                disparity_anchor=anchor,disparity_sign_anchor=sign_anchor,frame_binding=bindings,
                prior_image_field=j['preprocess']['apply_existing_field_offset'],
                historical_selection='All observation CSV rows, ignoring kept/residual columns; saved depth_mm used only to bind corner IDs')
    return data


def field_run(data,out):
    if 'frozen_K' not in data:
        rows,models=H.fold_run(data)
    else:
        # A bounded control for the nearly constant-normal corrected-board set:
        # This uses the saved replay K as a diagnostic, not independent truth.
        rows=[];models=[];frames=data['frames'];board=data['board']
        K,dist=data['frozen_K'],data['frozen_D']
        poses={f['key']:pnp(board,f['xy'],K,dist) for f in frames}
        for fold in range(5):
            train=[f for f in frames if f['fold']!=fold];test=[f for f in frames if f['fold']==fold]
            z=np.concatenate([poses[f['key']]['xyz'][:,2] for f in train])
            dd=np.concatenate([f['D'] for f in train]);xy=np.concatenate([f['xy'] for f in train])
            raw_ac=H.curve_fit(z,dd);off,field_ac=H.fit_field(z,dd,xy,data['size'])
            models.append(dict(fold=fold,K=K,D=dist,raw_ac=raw_ac,field_ac=field_ac,off=off,
                               train_keys=[f['key'] for f in train],test_keys=[f['key'] for f in test],
                               K_source=data['frozen_K_source']))
            for f in test:
                ref=poses[f['key']]['xyz'][:,2];raw=H.predict(f,None,raw_ac,data['size']);field=H.predict(f,off,field_ac,data['size'])
                common=np.isfinite(ref)&np.isfinite(raw)&np.isfinite(field)
                for state,pred in [('raw',raw),('field',field)]:
                    rows.append(dict(session=data['name'],key=f['key'],fold=fold,state=state,n=int(common.sum()),
                                     n_ref=len(ref),n_pred_finite=int(np.isfinite(pred).sum()),pnp_rms_px=poses[f['key']]['rms'],
                                     ref_zbar=float(ref[common].mean()),mae=float(np.mean(abs(pred[common]-ref[common]))),
                                     bias=float(np.mean(pred[common]-ref[common]))))
    dest=out/data['name'];dest.mkdir(parents=True,exist_ok=True)
    dump(dest/'field_models.json',models);dump(dest/'field_binding.json',{k:data[k] for k in [
        'name','source','uv','center','size','disparity_anchor','frame_binding','historical_selection']})
    pd.DataFrame(rows).to_csv(dest/'field_per_frame.csv',index=False)
    df=pd.DataFrame(rows);pivot=df.pivot(index='key',columns='state',values='mae');delta=pivot.field-pivot.raw
    rec=dict(protocol=data['name'],source=data['source'],frames=len(data['frames']),views=len(data['uv']),
             raw_mae_mm=float(pivot.raw.mean()),field_mae_mm=float(pivot.field.mean()),
             wins=int((delta<0).sum()),median_delta_mm=float(delta.median()),
             p=float(wilcoxon(delta).pvalue) if np.any(delta) else 1.,
             common_points=int(df[df.state=='raw'].n.sum()),reference_points=int(df[df.state=='raw'].n_ref.sum()),
             raw_finite_points=int(df[df.state=='raw'].n_pred_finite.sum()),field_finite_points=int(df[df.state=='field'].n_pred_finite.sum()),
             worst_frame_delta_mm=float(delta.max()),
             min_finite_noncenter_views=int(min(np.isfinite(f['D']).sum(1).min() for f in data['frames'])),
             disparity_anchor=data['disparity_anchor'],
             limits=['Relative to train-fold PnP, not SL/independent metric truth.',
                     'Same E28 estimator, but angular/provenance branches reported separately; no new transfer table.',
                     'Historic valid-frame selection is conditional; this rerun does not use stored Z/residual/kept for calibration.'])
    if 'frozen_K_source' in data:
        rec['reference_protocol']='Stored replay K/D frozen diagnostic; A/C/field target-train-only, not independent metric reference'
        rec['frozen_K_source']=data['frozen_K_source']
        rec['limits'][0]='Relative to PnP under frozen stored replay K/D; a diagnostic, not independent metric truth.'
    dump(dest/'field_summary.json',rec)
    return rec


def legacy_spacing(out):
    cases={
      '0825_xy':('flexiv_xy_checkerboard_fov_yaw_20260825',{
          'field':'derived_xy_spacing/xy_corner_spacing_analysis.json',
          'no_field':'derived_xy_spacing_no_field_offset/xy_corner_spacing_analysis.json'}),
      '0825_xyz':('flexiv_xyz_checkerboard_scan_20260825_163029',{
          'field':'derived_xyz_spacing/field/summary.json','no_field':'derived_xyz_spacing/no_field/summary.json'}),
    }
    rows=[];summaries=[]
    for label,(session,files) in cases.items():
        datasets={state:read_source(out,'data/sessions/'+session+'/'+p) for state,p in files.items()}
        roster={state:{r['frame_index']:r for r in j['frames']} for state,j in datasets.items()}
        shared=set.intersection(*[set(x) for x in roster.values()])
        accepted=[key for key in sorted(shared) if all(roster[s][key].get('accepted',roster[s][key].get('checkerboard_ok',False)) for s in roster)]
        for state,bykey in roster.items():
            for key in accepted:
                f=bykey[key]
                for axis in ['horizontal','vertical']:
                    metric=f.get(axis+'_median_mm',f.get(axis,{}).get('median_mm'))
                    if metric is None or not np.isfinite(metric):continue
                    rows.append(dict(protocol=label,session=session,state=state,key=key,axis=axis,
                                     spacing_mm=float(metric),nominal_mm=15.,abs_nominal_diff_mm=abs(float(metric)-15.),
                                     visible_corners=f.get('visible_corners',f.get('corner_count')),
                                     valid_depth_corners=f.get('valid_depth_corners')))
        for axis in ['horizontal','vertical']:
            rr=[r for r in rows if r['protocol']==label and r['axis']==axis]
            for state in ['field','no_field']:
                v=[r for r in rr if r['state']==state]
                summaries.append(dict(protocol=label,axis=axis,state=state,shared_frame_candidates=len(shared),
                                      common_accepted_frames=len(accepted),n=len(v),
                                      median_spacing_mm=float(np.median([r['spacing_mm'] for r in v])),
                                      mean_abs_frame_median_vs_nominal_mm=float(np.mean([r['abs_nominal_diff_mm'] for r in v]))))
    pd.DataFrame(rows).to_csv(out/'legacy_spacing_per_frame_axis.csv',index=False)
    dump(out/'legacy_spacing_summary.json',dict(results=summaries,
        boundary='Reaggregation of historical per-frame scalar tables only, not rerun depth/geometry, no raw corner coordinates or old model inference. Nominal 15 mm is a recorded reference, not independent length truth.'))
    return summaries


def overview(out):
    inventory=json.loads((out/'remote_inventory.json').read_text(encoding='utf-8'))
    centers=json.loads((out/'center_summary.json').read_text(encoding='utf-8'))
    fields=json.loads((out/'field_summary.json').read_text(encoding='utf-8'))
    e28=json.loads((E28/'summary.json').read_text(encoding='utf-8'))
    prior={H.ASSETS[s['session']][0]:s for s in e28['sessions']}
    center_by={s['name']:s for s in centers if s['status']=='center_folds_complete'}
    raw_protos={v[0]:k for k,v in GEOMETRY.items() if not k.endswith('priorfield')}
    special={
      '20260625_handeye_v2':('center_images_target_unbound','24 retained center PNGs; nominal 11x8 checkerboard redetection 0/24. Representative images show circular dots rather than the named checkerboard; target dimensions/IDs unbound. No focal/depth accuracy conclusion.'),
      'camera_lf_calib_20260704_2030':('white_mla_checked_e26','30 White images; MLA/mean-white/lattice assets independently rechecked in E26. White session, no board depth calibration.'),
      'daheng_holegrid_fix_20260824_205015':('extrinsic_correction_result_only','No captured images; result is a derived hand-eye/hole-grid rigid correction, not LF intrinsics or LF-SL T.'),
      'flexiv_handeye_sweep_src_20260824':('pose_plan_metadata_only','41 raw JSON metadata records and selected_poses; no raw image or center image. Robot pose plan is not optical calibration observations.'),
      'flexiv_xy_checkerboard_fov_yaw_20260825':('legacy_spacing_table_only','14 raw images and paired spacing scalar tables; only two annotated center previews retained. Full corner coordinates and multi-view observations unavailable in saved results; new center extraction/identity binding would be needed.'),
      'flexiv_xyz_checkerboard_scan_20260825_163029':('legacy_spacing_table_only','62 raw images, 60 planned evaluation rows, 53 accepted in both legacy branches; no retained clean center images/full corner coordinates/multi-view D. Scalar tables reaggregated only.'),
      'lf_v6_corner_cross5x5_20260709':('derived_evaluation_container','No new raw acquisition; contains model/geometry evaluation outputs of 0703/0704/0620. Source sessions already counted; not an independent optical session.'),
    }
    rows=[]
    for s in inventory['sessions']:
        name=s['session_id'];raw=s.get('raw_file_counts',{})
        row=dict(session_id=name,remote_exists=s['exists'],raw_png_images=raw.get('.png',0),raw_metadata_json=raw.get('.json',0),
                 original_reconciliation_raw_count=next(r['raw_count'] for r in session_roster() if r['session_id']==name),
                 derived_asset_files=len(s['files']),new_center_frames=0,new_field_protocols=[],existing_e28_frames=0)
        if name in prior:
            row.update(status='existing_e28_conditional_validation',existing_e28_frames=prior[name]['n'],
                       reason='Already independently recomputed in E28; retained 9-view MAT roster. Current session raw counts refreshed, no duplicate rerun or sample-count addition.')
        elif name in center_by:
            row.update(status='new_center_validation',new_center_frames=center_by[name]['frames'],
                       reason='Whole-image K/D/pose-conditional reprojection completed; recorded target/pixel conventions bound. No independent metric truth.')
            if name in raw_protos:
                protocols=['0620_circle37_raw','0620_cross9_raw'] if name=='20260620_handeye_v1' else [raw_protos[name]]
                if name=='flexiv_lf_checkerboard_corrected_20260824':
                    protocols+=['0824_corrected_cross9_priorfield','0824_corrected_cross9_raw_frozen_replay_K']
                row.update(status='new_center_and_field_validation',new_field_protocols=protocols)
            if name=='flexiv_handeye_recalib_20260812_205600':
                row['reason']+=' Historical event remains provided-K hand-eye update; this new offline K check is not evidence of physical refocus.'
        elif name in special:
            status,reason=special[name];row.update(status=status,reason=reason)
        else:
            assert raw.get('.png',0)==raw.get('.json',0)==0
            row.update(status='empty_initialization',reason='Session metadata only; zero captured images, no calibration observations.')
        rows.append(row)
    dump(out/'session_status.json',rows);pd.DataFrame(rows).to_csv(out/'session_status.csv',index=False)
    identity=json.loads((out/'raw_source_identity.json').read_text(encoding='utf-8'))
    by_source={(r['session_id'],Path(r['raw_image']).stem):r for r in identity['records']}
    source_rows=[]
    for f in fields:
        name='20260620_handeye_v1' if f['protocol'].startswith('0620') else (
             'flexiv_handeye_replay_20260824_210626' if f['protocol'].startswith('0824_replay') else
             'flexiv_lf_checkerboard_corrected_20260824')
        binding=json.loads((out/f['protocol']/'field_binding.json').read_text(encoding='utf-8'))
        for b in binding['frame_binding']:
            raw=by_source[(name,b['key'])]
            source_rows.append(dict(protocol=f['protocol'],session_id=name,key=b['key'],frame_id=raw['frame_id'],
                                    raw_image=raw['raw_image'],raw_sha256=raw['sha256'],views=f['views'],
                                    K_reference='stored_replay_K_diagnostic' if 'frozen_K_source' in f else 'target_train_fold_K'))
    pd.DataFrame(source_rows).to_csv(out/'field_source_subset.csv',index=False)
    spacing=legacy_spacing(out)
    summary=dict(scope='All 21 Ubuntu sessions explicitly named in coverage_matrix; 16 newly reconciled, 5 E28 retained statuses. No unrelated sessions.',
                 sessions=rows,center_results=centers,field_results=fields,legacy_spacing=spacing,
                 numeric_K_session_ids=sorted(center_by),field_source_subset=source_rows,
                 counts=dict(named_sessions=len(rows),existing_e28_sessions=len(prior),new_center_sessions=len(center_by),
                             new_center_frames=sum(r['new_center_frames'] for r in rows),new_field_protocols=len(fields),
                             field_source_path_records=21+11+12,field_protocol_frame_occurrences=sum(x['frames'] for x in fields),
                             remaining_target_unbound_sessions=1,empty_initializations=sum(r['status']=='empty_initialization' for r in rows)),
                 limits=['Current source copies do not recover immutable historical optics versions.',
                         'Saved valid/selected rosters impose conditional selection; no SL or independent length truth.',
                         'K/D flexibility and motion coverage constrain identifiability; small reprojection error is not physical K accuracy.',
                         '37-view circle, 9-view cross, and prior image-field branches are distinct protocols, never independent source acquisitions.'])
    dump(out/'summary.json',summary)
    draw_summary(summary,out)
    return summary


def draw_summary(summary,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    centers=[s for s in summary['center_results'] if s['status']=='center_folds_complete']
    labels=['0620','0701','0812 late','0824 replay','0824 corrected']
    x=np.arange(len(centers));fig,axs=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
    for idx,model in enumerate(['radial2','radial2_tangential']):
        rows=[next(r for r in s['models'] if r['model']==model) for s in centers]
        xx=x+(-.18 if idx==0 else .18)
        axs[0].bar(xx,[r['median_rms_px'] for r in rows],.36,label=model)
        axs[1].bar(xx,[r['fx_fold_cv']*100 for r in rows],.36,label=model)
    axs[2].bar(x,[s['coverage_under_saved_K_diagnostic']['max_pairwise_normal_angle_deg'] for s in centers])
    for ax in axs:ax.set_xticks(x,labels,rotation=35,ha='right')
    axs[0].set_ylabel('held-out pose-conditioned RMS (px)');axs[0].legend(fontsize=7)
    axs[1].set_ylabel('fx across-fold CV (%)');axs[1].set_yscale('log')
    axs[2].set_ylabel('saved-K board normal span (degrees)');axs[2].set_yscale('log')
    fig.suptitle('E35: low pixel residual can coexist with weak K identification; five retained center rosters')
    fig.savefig(out/'center_identifiability.png',dpi=160);plt.close(fig)
    fields=summary['field_results'];names=['0620 circle37','0620 cross9','0824 replay raw','0824 corrected raw',
                                        '0824 prior image-field','0824 frozen stored K']
    fig,ax=plt.subplots(figsize=(12,4.4),layout='constrained');x=np.arange(len(fields))
    ax.bar(x-.18,[r['raw_mae_mm'] for r in fields],.36,label='before new output correction')
    ax.bar(x+.18,[r['field_mae_mm'] for r in fields],.36,label='after train-fold output correction')
    ax.set_xticks(x,names,rotation=25,ha='right');ax.set_ylabel('frame-equal Z MAE vs named PnP reference (mm)')
    ax.set_title('E35: within-protocol changes only; six branches reuse 44 source paths, no cross-branch metrology ranking')
    ax.legend(fontsize=8);fig.savefig(out/'field_protocols.png',dpi=160);plt.close(fig)
    root=out/'sources/data/sessions/20260625_handeye_v2/derived/handeye_branch_resolved_20260710/center_views'
    images=sorted(root.glob('*.png'));selected=[images[0],images[len(images)//2],images[-1]]
    fig,axs=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
    for ax,p in zip(axs,selected):ax.imshow(cv2.imread(str(p),0),cmap='gray',vmin=0,vmax=255);ax.set_title(p.stem[-10:],fontsize=9);ax.axis('off')
    fig.suptitle('0625 retained center images: target identity differs from nominal checkerboard; no new capture')
    fig.savefig(out/'0625_target_contact.png',dpi=140);plt.close(fig)


def validate_outputs(out):
    summary=json.loads((out/'summary.json').read_text(encoding='utf-8'));checks={}
    def check(name,value,**evidence):checks[name]=dict(passed=bool(value),**evidence)
    roster={r['session_id'] for r in session_roster()};rows=summary['sessions']
    check('all_named_sessions',len(rows)==21 and {r['session_id'] for r in rows}==roster and all(r['remote_exists'] for r in rows))
    inventory=json.loads((out/'remote_inventory.json').read_text(encoding='utf-8'))
    check('remote_scope',all(any(f['path'].startswith(REMOTE+'/data/sessions/'+name+'/') for name in roster)
          for s in inventory['sessions'] for f in s['files']))
    mismatch=[];copies=0
    for manifest in ['fetch_manifest.json','fetch_followup_manifest.json','source_code_manifest.json']:
        for r in json.loads((out/manifest).read_text(encoding='utf-8')):
            if not r['exists']:continue
            copies+=1
            if hashlib.sha256(Path(resolve_runtime_path(r['local'])).read_bytes()).hexdigest()!=r['sha256']:mismatch.append(r['path'])
    check('source_copy_hashes',not mismatch,copied_files=copies,mismatches=mismatch)
    sessions=summary['numeric_K_session_ids'];center_frames=0;center_models=0
    center_ok=True
    for name in sessions:
        models=json.loads((out/name/'center_models.json').read_text(encoding='utf-8'))
        per=pd.read_csv(out/name/'center_per_frame.csv');center_frames+=per[per.model=='radial2'].shape[0];center_models+=len(models)
        center_ok &= len(models)==10 and all(not set(m['train_keys'])&set(m['test_keys']) and
                         np.isfinite(m['K']).all() and np.isfinite(m['D']).all() for m in models)
        for model in ['radial2','radial2_tangential']:
            test=[k for m in models if m['model']==model for k in m['test_keys']]
            center_ok &= len(test)==len(set(test))==len(per[per.model==model])
    check('center_train_test_folds',center_ok and center_frames==79 and center_models==50,
          numeric_sessions=sessions,frames=center_frames,models=center_models)
    red=json.loads((out/'20260625_handeye_v2/redetection.json').read_text(encoding='utf-8'))
    check('0625_nominal_target_failure',red['requested']==24 and red['detected']==0)
    field_ok=True;disparity_max=0.;coord_max=0.;depth_id_max=0.
    for f in summary['field_results']:
        name=f['protocol'];models=json.loads((out/name/'field_models.json').read_text(encoding='utf-8'))
        binding=json.loads((out/name/'field_binding.json').read_text(encoding='utf-8'))
        field_ok &= len(models)==5 and all(not set(m['train_keys'])&set(m['test_keys']) for m in models)
        field_ok &= f['common_points']==f['reference_points']==f['raw_finite_points']==f['field_finite_points']
        disparity_max=max(disparity_max,f['disparity_anchor'])
        for b in binding['frame_binding']:
            coord_max=max(coord_max,b.get('coordinate_match_px') or b.get('max_within_frame_coordinate_match_px',0))
            depth_id_max=max(depth_id_max,b.get('stored_plane_identity_max_depth_diff_mm',0))
    check('field_folds_and_full_coverage',field_ok,protocols=len(summary['field_results']))
    check('disparity_and_corner_identity',disparity_max<1e-10 and coord_max<.1 and depth_id_max<.1,
          disparity_max_diff=disparity_max,coordinate_max_diff_px=coord_max,stored_plane_id_max_diff_mm=depth_id_max)
    ids=json.loads((out/'raw_source_identity.json').read_text(encoding='utf-8'))
    subset=summary['field_source_subset']
    check('source_path_denominators',ids['source_paths']==ids['unique_raw_byte_hashes']==44 and
          len(subset)==89 and len({r['raw_sha256'] for r in subset})==44,
          source_paths=ids['source_paths'],unique_raw_byte_hashes=ids['unique_raw_byte_hashes'],protocol_frame_occurrences=len(subset))
    control=next(f for f in summary['field_results'] if 'frozen_K_source' in f)
    source=read_source(out,control['frozen_K_source'])
    sourceK=np.asarray(source['camera_intrinsics']['camera_matrix']);sourceD=np.asarray(source['camera_intrinsics']['dist_coeffs'])
    frozen=json.loads((out/control['protocol']/'field_models.json').read_text(encoding='utf-8'))
    check('frozen_K_diagnostic_label','diagnostic' in control['reference_protocol'] and 'not independent' in control['reference_protocol']
          and all(np.array_equal(m['K'],sourceK) and np.array_equal(m['D'],sourceD) for m in frozen),
          source_data_dirs=source.get('data_dirs'),source_sample_count=source.get('sample_count'))
    report=REPO/'docs/calibration/experiments/20261009_deploy_remaining_sessions_e35.md';missing=[]
    for href in re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8')):
        if href.startswith(('http:','https:','#')):continue
        p=Path(href) if re.match(r'^[A-Za-z]:[/\\]',href) else report.parent/href
        if p.resolve()==(out/'validation.json').resolve():continue
        if not p.exists():missing.append(str(p))
    check('report_links',not missing,missing=missing)
    result=dict(all_passed=all(x['passed'] for x in checks.values()),checks=checks)
    dump(out/'validation.json',result)
    if not result['all_passed']:raise ValueError([k for k,v in checks.items() if not v['passed']])
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['discover','fetch','fetch-followup','fetch-source','identity','detect','centers','fields','overview','validate'])
    ap.add_argument('--out',type=Path,default=OUT)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    if args.action=='discover':
        r=discover(args.out)
        print(json.dumps(dict(sessions=len(r['sessions']),files=sum(len(x['files']) for x in r['sessions']))))
    elif args.action=='fetch':
        r=fetch(args.out);print(json.dumps(dict(requested=len(r),fetched=sum(x['exists'] for x in r),bytes=sum(x.get('bytes',0) for x in r))))
    elif args.action=='fetch-followup':
        images,rows=fetch_followup(args.out);print(json.dumps(dict(center_image_count=sum(len(x['center_images']) for x in images),fetched=len(rows))))
    elif args.action=='fetch-source':
        paths=[REMOTE+'/src/lfdisp/calibration/'+s for s in ['checkerboard.py','camera_handeye/solver.py','camera_intrinsics/__init__.py']]
        rows=fetch_paths(paths,args.out);dump(args.out/'source_code_manifest.json',rows)
        print(json.dumps(dict(fetched=sum(x['exists'] for x in rows))))
    elif args.action=='identity':
        r=raw_identity(args.out);print(json.dumps(dict(paths=r['source_paths'],unique_hashes=r['unique_raw_byte_hashes'],duplicate_groups=r['duplicate_byte_groups'])))
    elif args.action=='detect':
        r=detect_centers(args.out);print(json.dumps([dict(name=x['name'],requested=x['requested'],detected=x['detected']) for x in r]))
    elif args.action=='centers':
        cv2.setNumThreads(1)
        data=[load_centers(args.out,name) for name in DETECTIONS]
        for name in ['20260625_handeye_v2','flexiv_lf_checkerboard_corrected_20260824']:
            if (args.out/name/'redetection.json').exists():data.append(load_redetected(args.out,name))
        summaries=[center_folds(d,args.out) for d in data]
        dump(args.out/'center_summary.json',summaries)
        print(json.dumps([dict(name=x['name'],frames=x['frames'],status=x['status']) for x in summaries]))
    elif args.action=='fields':
        cv2.setNumThreads(1)
        data=[load_circle37(args.out)]+[load_csv_geometry(args.out,name) for name in GEOMETRY]
        base=next(d for d in data if d['name']=='0824_corrected_cross9_raw')
        replay=load_centers(args.out,'flexiv_handeye_replay_20260824_210626')
        data.append(dict(base,name='0824_corrected_cross9_raw_frozen_replay_K',
                         frozen_K=replay['stored_K'],frozen_D=replay['stored_D'],frozen_K_source=replay['stored_result']))
        r=[field_run(d,args.out) for d in data]
        dump(args.out/'field_summary.json',r);print(json.dumps(r,ensure_ascii=False))
    elif args.action=='overview':
        r=overview(args.out);print(json.dumps(r['counts']))
    elif args.action=='validate':
        r=validate_outputs(args.out);print(json.dumps(dict(all_passed=r['all_passed'],checks=len(r['checks']))))


if __name__=='__main__':main()
