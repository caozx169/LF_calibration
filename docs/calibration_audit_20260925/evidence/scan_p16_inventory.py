"""Metadata/header-only P16 inventory. Run via SSH stdin; no application imports."""
import ast
import collections
import datetime
import json
import math
import os
from pathlib import Path
import re
import struct

REPRO=Path(r'D:\LFdisp_repro_20260924')
PA=Path(r'D:\LFdisp_PA_0806')
def jread(p):
    try:return json.loads(p.read_text(encoding='utf-8'))
    except Exception as e:return {'read_error':str(e)}
def compact(x,depth=0):
    if depth>6:return '[details omitted]'
    if isinstance(x,dict):return {k:compact(v,depth+1) for k,v in x.items() if k not in ['frames','samples','observations','points','corners','per_frame','per_corner']}
    if isinstance(x,list):return [compact(v,depth+1) for v in x] if len(x)<=15 else {'list_count':len(x)}
    if isinstance(x,float) and not math.isfinite(x):return None
    return x
def header(p):
    try:
        with p.open('rb') as f:
            h=f.read(30)
            if p.suffix.lower()=='.npy' and h[:6]==b'\x93NUMPY':
                major=h[6];nbytes=2 if major==1 else 4;f.seek(8)
                n=struct.unpack('<H' if nbytes==2 else '<I',f.read(nbytes))[0]
                d=ast.literal_eval(f.read(n).decode('utf-8' if major==3 else 'latin1'))
                return {'shape':d['shape'],'dtype':d['descr'],'fortran_order':d['fortran_order'],'header_only':True}
            if p.suffix.lower()=='.png' and h[:8]==b'\x89PNG\r\n\x1a\n':
                w,hh=struct.unpack('>II',h[16:24]);return {'shape_hw':[hh,w],'header_only':True}
            if p.suffix.lower()=='.bmp' and h[:2]==b'BM':
                w,hh=struct.unpack('<ii',h[18:26]);return {'shape_hw':[abs(hh),w],'header_only':True}
    except Exception as e:return {'header_error':str(e)}
    return None
def fileinfo(p,base=None):
    stat=p.stat()
    r={'path':str(p),'relative_path':str(p.relative_to(base)) if base else None,'bytes':stat.st_size,'modified':datetime.datetime.fromtimestamp(stat.st_mtime).isoformat()}
    if p.suffix.lower() in ('.npy','.png','.bmp'):r['header']=header(p)
    return r
def evlines(p,keys):
    try:
        lines=p.read_text(encoding='utf8').splitlines();return {k:next((i+1 for i,s in enumerate(lines) if k in s),None) for k in keys}
    except Exception:return {}
def group(p,kind):
    fs=sorted(x for x in p.iterdir() if x.is_file())
    files=[fileinfo(x,p) for x in fs]
    native=[f['relative_path'] for f in files if f.get('header') and f['header'].get('shape_hw',f['header'].get('shape'))==[7000,9344]]
    # NPY header shape is a tuple before JSON conversion.
    native.extend(f['relative_path'] for f in files if f.get('header') and f['header'].get('shape')==(7000,9344) and f['relative_path'] not in native)
    xyz=[f['relative_path'] for f in files if f['relative_path'] in ['sl_frame.npy','frame_data.npy']]
    metadata={}
    for name in ['capture.json','manifest.json','session.json']:
        q=p/name
        if q.exists():metadata[name]=compact(jread(q))
    for name in ['extrinsics_candidate.json','extrinsics_two_board.json']:
        q=p/name
        if q.exists():
            d=jread(q);metadata[name]={k:v for k,v in d.items() if k in ['coordinate_convention','calibration_source','status','fit','limitations','T_LF_from_SL']}
    invalid=p/'INVALID_GRAY.md'
    if invalid.exists():metadata['INVALID_GRAY.md']=invalid.read_text(encoding='utf8')
    sp=p/'summary.json'
    summary={'exists':sp.exists(),'policy':'Metric values not imported or endorsed by this metadata audit.'}
    if sp.exists():
        d=jread(sp);summary['keys']=list(d) if isinstance(d,dict) else ['list'];summary['metadata']={k:compact(d[k]) for k in ['created_at','test','source_config','config_path','settings','capture','files','artifacts','reference_z_mm','frame_count'] if isinstance(d,dict) and k in d}
    return {'sample_key':p.name,'kind':kind,'path':str(p),'files':files,'native_lf_files':native,'native_sl_xyz_containers':xyz,
            'structured_depth_files':[f['relative_path'] for f in files if 'structured_depth.tif'==f['relative_path']],
            'pairing':'common directory key with LF sensor frame(s) and native SL XYZ' if native and xyz else 'directory/file co-presence only; inspect kind before claiming cross-device pairing',
            'metadata':metadata,'summary':summary}

groups=[]
for p in sorted((REPRO/'pairs').iterdir()):
    if p.is_dir():groups.append(group(p,'recent_LF_SL_static_pair'))
for p in sorted((REPRO/'bundle/data/depth_debug_cases').iterdir()):
    if p.is_dir():groups.append(group(p,'copied_Ubuntu_replay_raw'))
for label in ['CharuCo','checker','white']:
    p=PA/'data'/label
    if p.exists():groups.append(group(p,'legacy_LF_calibration_raw'))
for kind in ['accuracy','ball','ball_pair','fps','resolution']:
    q=PA/'acceptance_results'/kind
    if q.exists():
        for p in sorted(q.iterdir()):
            if p.is_dir():groups.append(group(p,'legacy_acceptance_'+kind))

calibration_assets=[]
for base in [PA/'calibration', REPRO/'bundle/assets/rigs/20260526_2']:
    if not base.exists():continue
    for p in base.rglob('*'):
        if not p.is_file() or p.suffix.lower() not in ['.json','.mat','.yaml','.md']:continue
        if any(part in ['metadata','__pycache__','views_cross5x5_prefield'] for part in p.parts):continue
        item=fileinfo(p,base)
        if p.suffix=='.json':
            d=jread(p)
            if isinstance(d,dict):
                wanted=['created_at','calibration_id','pipeline','stage','source','source_sessions','data_dirs','source_dir','session_id','frame_count','checkerboard','charuco','camera_intrinsics','intrinsics_result','selected_assets','coordinate_convention','source_data','inputs','model_signature','depth_coefficients','coef','model_coef','selected_coef','valid_sample_count','depth_range_mm','light_field_offset_mm','reference_distance_mm','calibration_kind','method','note','notes']
                item['metadata']={k:compact(d[k]) for k in wanted if k in d}
                item['all_top_level_keys']=list(d)
        calibration_assets.append(item)
selected=[]
for p in [REPRO/'lf_intrinsics.json',PA/'acceptance_viewer/config.json']+[p for p in PA.glob('*105mm*') if p.is_file()]:
    it=fileinfo(p)
    if p.suffix=='.json':it['metadata']=compact(jread(p))
    selected.append(it)
runtime_evidence={}
for p in [REPRO/'results/p16_throughput.json',REPRO/'results/p16_pipeline.json']:
    if p.exists():
        d=jread(p);runtime_evidence[str(p)]={k:d[k] for k in ['phase','config','raw_files','input_shape','amp','scope'] if k in d}
for p in [REPRO/'bundle/configs/rigs/rig_20260526_2.yaml',REPRO/'bundle/assets/rigs/20260526_2/manifest.yaml']:
    if p.exists():runtime_evidence[str(p)]={'text':p.read_text(encoding='utf8')}

root_listing={str(r):[{'name':p.name,'directory':p.is_dir(),'bytes':p.stat().st_size if p.is_file() else None} for p in sorted(r.iterdir())] for r in [REPRO,PA]}
sources={}
for p,keys in [(REPRO/'capture_extrinsics.py',['meta=','lf_capture','sl_frame.npy','SensorSetWorkMode']),
               (REPRO/'process_pair.py',['throughput_support','lf_depth','lf_disp']),
               (REPRO/'analyze_pair.py',['lf_intrinsics.json','sl_frame.npy','4:7','coordinate_convention']),
               (REPRO/'refine_pair.py',['fit','solvePnP']),
               (PA/'tools/capture_ball.py',['reference_z_mm','frame_data.npy']),
               (PA/'acceptance_viewer/backends.py',['reference_z_mm','z_coordinate'])]:
    sources[str(p)]={'evidence_lines':evlines(p,keys)}
out={'schema':'p16_metadata_inventory_v1','created_at':datetime.datetime.now().isoformat(),'host':'P16Gen2','roots':[str(REPRO),str(PA)],
     'requested_legacy_root':{'path':r'D:\LFdisp\_PA\_0806','exists':Path(r'D:\LFdisp\_PA\_0806').exists()},
     'scope':'Only two named roots and their relevant calibration/capture branches; header and JSON/source reads only. No hardware, service, model or calibration execution.',
     'score_policy':'No withdrawn temporary 2x2 metrics are used. Retained artifacts are inventory entries, not endorsed precision results.',
     'groups':groups,'calibration_assets':calibration_assets,'selected_configs_and_copies':selected,'root_listing':root_listing,'source_evidence':sources,'runtime_provenance':runtime_evidence}
print(json.dumps(compact(out) if False else out,ensure_ascii=True,indent=2,allow_nan=False))
