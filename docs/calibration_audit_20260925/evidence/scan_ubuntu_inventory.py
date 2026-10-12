"""Read-only metadata inventory, run on Ubuntu by stdin; JSON goes to stdout."""
import collections
import datetime
import json
import math
import os
from pathlib import Path
import re
import struct
import zipfile

ROOT = Path('/home/caozx/LFdisp_deploy')
PATTERN = re.compile(r'calib|checker|handeye|white|lf_v6|holegrid_fix', re.I)
RESULT = re.compile(r'summary|result|assessment|report|comparison|protocol|cross_eval|spacing_analysis', re.I)
ARRAY_SKIP = {'frames', 'samples', 'records', 'detections', 'points', 'corners', 'per_frame', 'per_sample', 'history'}
CURATED = {
 '20260620_handeye_v1':{'board_mm':20,'role':'Legacy migrated Piper hand-eye and PnP field calibration; old evaluation reference'},
 '20260625_handeye_v2':{'board_mm':20,'role':'Legacy migrated raw hand-eye session; no session-local result found'},
 'calib_checker_20260701_153457':{'board_mm':20,'role':'Piper hand-eye, old-K vs reestimated-K and branch-resolved variants'},
 'calib_checker_20260709_234312':{'board_mm':20,'role':'Independent 0709 20mm acquisition; directory also stores eval_0704 25mm cross-evaluation, not a board conflict'},
 'camera_lf_calib_20260703_141650':{'board_mm':25,'role':'Corrected 25mm calibration, cross5x5 candidate; earlier 20mm interpretation invalid','correction_evidence':'docs/calibration/lf_camera_accuracy_robustness_fable_handoff_20260710.md:191-211'},
 'camera_lf_calib_20260704_1520':{'board_mm':25,'role':'Corrected 25mm calibration; root raw also has seven small auxiliary PNGs excluded from native count','correction_evidence':'docs/calibration/lf_camera_accuracy_robustness_fable_handoff_20260710.md:191-211'},
 'camera_lf_calib_20260704_2030':{'board_mm':None,'role':'White-board optical/MLA lattice and bad-mask reference; not checkerboard depth calibration'},
 'camera_lf_calib_20260715_225107':{'board_mm':'unknown','role':'Empty initialized session; zero raw frames'},
 'camera_lf_calib_20260715_230357':{'board_mm':'unknown','role':'Empty initialized session; zero raw frames'},
 'checker_105mm_20260916_190312':{'board_mm':15,'role':'Empty initialized 15mm metadata session; not calibration evidence'},
 'checker_105mm_20260916_192028':{'board_mm':20,'role':'Empty initialized 20mm metadata session; not calibration evidence'},
 'checker_105mm_20260916_192035':{'board_mm':25,'role':'Active LF 105mm depth calibration source: 21 K/modelcoef samples; 17 field samples'},
 'daheng_holegrid_fix_20260824_205015':{'board_mm':'not checkerboard','role':'Hole-grid handeye fix analysis; no LF raw under raw/ detected'},
 'flexiv_handeye_20260811_173648':{'board_mm':15,'role':'Refocus 0812 K/PnP field source, 81 captured; K66 and field68 accepted'},
 'flexiv_handeye_recalib_20260812_205600':{'board_mm':15,'role':'Handeye recalibration 11 poses and model-plane validation'},
 'flexiv_handeye_replay_20260824_210626':{'board_mm':15,'role':'11-pose replay and retained prefield view observations'},
 'flexiv_handeye_sweep_src_20260824':{'board_mm':'unknown','role':'Planning/source placeholder; no raw data or result found'},
 'flexiv_lf_checkerboard_corrected_20260824':{'board_mm':15,'role':'12-pose corrected replay, prefield vs 0812 field geometry coefficients'},
 'flexiv_xy_checkerboard_fov_yaw_20260825':{'board_mm':15,'role':'14-pose model full-chain XY/yaw grid-spacing evaluation'},
 'flexiv_xyz_checkerboard_scan_20260825_163029':{'board_mm':15,'role':'62 saved raw records; 60 analysis frames and 53 accepted in field/no-field comparison'},
 'lf_v6_corner_cross5x5_20260709':{'board_mm':'25 for0703/0704,20 forold','role':'Derived cross-eval/fixed-PnP/slope result container; no new raw acquisition'},
}

def read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception as exc:
        return {'_read_error': str(exc)}

def compact(value, depth=0):
    if depth > 8:
        return '[nested details omitted]'
    if isinstance(value, dict):
        return {k: compact(v, depth+1) for k,v in value.items() if k not in ARRAY_SKIP}
    if isinstance(value, list):
        if len(value) <= 20 and all(not isinstance(v,dict) for v in value):
            return value
        return {'_list_length': len(value)}
    return value

def evidence_line(path, keys):
    try:
        lines=path.read_text(encoding='utf-8').splitlines()
        return {k:next((i+1 for i,s in enumerate(lines) if '"'+k+'"' in s),None) for k in keys}
    except Exception:
        return {}

sessions=[]
excluded=[]
for directory in sorted((ROOT/'data/sessions').iterdir()):
    if not directory.is_dir(): continue
    sf=directory/'session.json'
    meta=read_json(sf) if sf.exists() else {}
    purpose=str(meta.get('purpose','')) if isinstance(meta,dict) else ''
    chosen=bool(PATTERN.search(directory.name+' '+purpose))
    if not chosen:
        excluded.append({'id':directory.name,'purpose':purpose,'reason':'No calibration/checker/white/handeye name or declared purpose; retained in scope index, not counted as LF calibration.'})
        continue
    files=[]
    for base,_,names in os.walk(directory, followlinks=False):
        files.extend(Path(base)/n for n in names)
    raw=[p for p in files if 'raw' in p.relative_to(directory).parts and p.suffix.lower() in ('.png','.bmp','.tif','.tiff','.npy')]
    sl=[p for p in files if p.suffix.lower()=='.mpdat']
    clouds=[p for p in files if p.suffix.lower() in ('.ply','.pcd')]
    declared_frames=meta.get('frames',[]) if isinstance(meta,dict) else []
    referenced=[]
    for frame in declared_frames:
        if isinstance(frame,dict) and frame.get('image'):
            p=Path(frame['image']);p=p if p.is_absolute() else directory/p
            referenced.append({'image':str(p),'exists':p.exists(),'metadata':frame.get('metadata')})
    raw_json=sorted(p for p in files if p.parent==directory/'raw' and p.suffix=='.json')
    sample_meta=read_json(raw_json[0]) if raw_json else {}
    shape_counts=collections.Counter()
    for p in raw:
        if p.suffix.lower()=='.png':
            try:
                with p.open('rb') as f:header=f.read(24)
                if header[:8]==b'\x89PNG\r\n\x1a\n':
                    width,height=struct.unpack('>II',header[16:24]);shape_counts[f'{height}x{width}']+=1
            except Exception:shape_counts['header_read_error']+=1
    outputs=[]
    assets={'intrinsics_json':[], 'handeye_json':[], 'field_offset':[], 'coef':[], 'other_mat':[]}
    for p in files:
        name=p.name.lower()
        rel=str(p.relative_to(ROOT))
        if p.suffix=='.json' and (RESULT.search(name) or name.startswith('coef_')) and 'raw' not in p.parts:
            d=read_json(p)
            outputs.append({'path':rel,'evidence_lines':evidence_line(p,['checkerboard','square_mm','sample_count','valid_samples','rmse','coef','train_label','eval_label','intrinsics_result','field_offset','runtime_source','checkpoint','summary']),'metadata':compact(d)})
        if p.suffix=='.json' and ('intrinsics' in name or 'center_handeye_result' in name): assets['intrinsics_json'].append(rel)
        if p.suffix=='.json' and 'handeye_result' in name: assets['handeye_json'].append(rel)
        if p.suffix in ('.mat','.npz'):
            if 'field' in name:assets['field_offset'].append(rel)
            elif 'coef' in name:assets['coef'].append(rel)
            else: assets['other_mat'].append(rel)
    sessions.append({
        'session_id':directory.name,'path':str(directory),'purpose':purpose,
        'curated_annotation':CURATED.get(directory.name,{}),
        'category':'LF calibration/evaluation by name/purpose; modality verified below',
        'declared_frame_count':meta.get('frame_count'), 'raw_lf_candidate_file_count':len(raw),
        'raw_png_header_shapes_h_w':dict(shape_counts),
        'raw_full_sensor_png_count':shape_counts.get('7000x9344',0),
        'raw_candidate_extensions':dict(collections.Counter(p.suffix for p in raw)),
        'declared_image_reference_count':len(referenced),'declared_image_files_present':sum(x['exists'] for x in referenced),
        'missing_declared_images':[x['image'] for x in referenced if not x['exists']],
        'declared_sample_image_map':referenced,
        'structured_light_mpdat_count':len(sl),'other_cloud_count':len(clouds),
        'paired_structured_light_status':'mpdat detected; pairing unknown' if sl else 'No mpdat found inside this session; external pairing unknown',
        'checkerboard_declared':meta.get('checkerboard','unknown'),
        'camera_declared':meta.get('camera','unknown'),
        'lens':'105mm from session name' if '105mm' in directory.name else 'unknown; do not inherit lens from current rig',
        'sample_metadata':compact({k:v for k,v in sample_meta.items() if k in ['frame_shape','frame_dtype','purpose','calibration_targets','checkerboard','camera','lf','rig_id']}) if isinstance(sample_meta,dict) else {},
        'session_metadata':compact(meta),
        'session_evidence':{'path':str(sf),'lines':evidence_line(sf,['purpose','frame_count','checkerboard','square_mm','camera'])},
        'assets':assets,'retained_results':outputs,
        'coverage_status':'Inspect retained_results for measured ranges; no fresh geometry/inference recomputation',
        'raw_files_relative':[str(p.relative_to(directory)) for p in raw],
    })

rig_assets=[]
for p in sorted((ROOT/'assets/rigs').rglob('*')):
    if not p.is_file() or p.suffix not in ('.json','.yaml','.mat','.npy','.tif','.txt'): continue
    if 'robot' in p.parts: continue
    item={'path':str(p),'size_bytes':p.stat().st_size,'symlink':p.is_symlink(),'resolved_path':str(p.resolve())}
    if p.suffix=='.json':item['metadata']=compact(read_json(p));item['evidence_lines']=evidence_line(p,['camera_intrinsics','checkerboard','square_mm','coef','summary','intrinsics_result','train_label','eval_label'])
    elif p.suffix in ('.yaml','.txt'):item['text']=p.read_text(encoding='utf-8',errors='replace')
    rig_assets.append(item)

research=[]
for base in [ROOT/'data/field_offset_v2_results',ROOT/'data/field_offset_v2_phases',ROOT/'data/experiments/v6realft_105mm_ood_probe']:
    if not base.exists():continue
    for p in base.rglob('*.json'):
        if 'backup' in p.parts: continue
        research.append({'path':str(p),'metadata':compact(read_json(p))})
archives=[]
for p in sorted((ROOT/'data').glob('*.zip')):
    with zipfile.ZipFile(p) as z:
        archives.append({'path':str(p),'entries':z.namelist(),'status_text':z.read('STATUS.md').decode('utf-8') if 'STATUS.md' in z.namelist() else None})

payload={
 'schema':'lf_calibration_inventory_ubuntu_v1','collected_at':datetime.datetime.now().isoformat(),
 'root':str(ROOT),'read_only':True,
 'count_semantics':'Raw file counts are filename/metadata inventory, not decoded image QA, pairing validation or independent poses. No model or calibration was run.',
 'sessions':sessions,'other_session_scope_index':excluded,'rig_assets':rig_assets,'research':research,'archives':archives,
 'authority':['assets/rigs/20260526_2/manifest.yaml selects current assets','STATUS.md is explicitly historical 2026-07-10','data/field_offset_v2_final.zip!/STATUS.md is final outcome for that exploration'],
}
payload['model_file_inventory']=[]
for family in ['lfdisp_v5_20260526_2','lfdisp_v6_pretrain_version_4']:
    for filename in ['last.ckpt','hparams.yaml']:
        p=ROOT/'assets/models'/family/filename
        payload['model_file_inventory'].append({'path':str(p),'exists':p.exists(),'size_bytes':p.stat().st_size if p.exists() else None,'symlink':p.is_symlink(),'resolved_path':str(p.resolve())})
def finite_json(value):
    if isinstance(value,float) and not math.isfinite(value):return None
    if isinstance(value,list):return [finite_json(v) for v in value]
    if isinstance(value,dict):return {k:finite_json(v) for k,v in value.items()}
    return value
payload['serialization_note']='Non-finite numeric values in source JSON are normalized to null; original source paths are retained for exact provenance.'
print(json.dumps(finite_json(payload),ensure_ascii=False,indent=2,allow_nan=False))
