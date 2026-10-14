"""E34: bounded live examination of the previously unclassified historical roots.

This is an inventory and independent 2D calibration experiment, never a writer
to source datasets. TIFF page floor(n/2) is a deterministic proxy, NOT an
assertion about the physical central view or angular order. Negative detection
only describes the sampled images. Hardware and physical board pitch stay
unknown unless an existing source manifest binds them.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT, resolve_runtime_path

import argparse
import collections
import concurrent.futures
import csv
import hashlib
import json
import multiprocessing
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image
from scipy.io import whosmat

ROOT = Path(__file__).resolve().parents[3]
OUT = RUNS_ROOT / 'calibration/20261009_unclassified_reconciliation'
INV = ROOT / 'docs/calibration/audits/20260925'
PATTERNS = [(11, 8), (8, 11), (8, 5), (5, 8), (19, 13), (13, 19),
            (26, 17), (17, 26), (14, 11), (11, 14), (9, 6), (6, 9)]
IM_EXT = {'.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp', '.avi'}
META_EXT = {'.json', '.txt', '.md', '.ini', '.cfg', '.mat', '.raw', '.blend',
            '.pfm', '.pcd', '.mpdat', '.ply', '.py', '.hdf5', '.h5', '.exr'}


def dump(p, x):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def norm(p):
    return str(p).replace('\\', '/').rstrip('/').casefold()


def under(p, parent):
    return norm(p) == norm(parent) or norm(p).startswith(norm(parent) + '/')


def tag(p):
    # A filesystem-safe output name, not a scientific duplicate/identity test.
    return hashlib.sha1(norm(p).encode('utf-8')).hexdigest()[:12]


def bounded_entries(p, limit=256):
    rows = []
    try:
        with os.scandir(p) as it:
            for e in it:
                if len(rows) >= limit:
                    return rows, True, None
                rows.append({'path': e.path, 'name': e.name, 'is_dir': e.is_dir(follow_symlinks=False)})
    except OSError as ex:
        return rows, False, str(ex)
    return rows, False, None


def dir_score(p):
    s = norm(p)
    # Names select what to inspect; they are never physical-identity evidence.
    score = 100 if re.search(r'check|checker|chess|board|intrin|calib', s) else 0
    score += 15 if '/lf/' in s or '/chosenviews' in s else 0
    score -= 100 if any(t in s for t in ['/depth', '/diagnostic', '/figure', '/screenshot', '/__macosx']) else 0
    score -= 60 if '/psf' in s else 0
    return score


def image_score(p):
    name = Path(p).stem.casefold()
    if re.search(r'(_x|_y|_z|_interp|_z_proj)$', name) or any(t in name for t in ['.depth', '.seg', 'mask']):
        return -100
    return 10 if re.fullmatch(r'\d+(_\d+)?', name) else 0


def small_metadata(p):
    p = Path(p)
    rec = {'path': str(p), 'suffix': p.suffix.lower()}
    try:
        rec['bytes'] = p.stat().st_size
        with p.open('rb') as f:
            raw = f.read(8192)
        rec['header_hex_first32'] = raw[:32].hex()
        if p.suffix.lower() == '.mat':
            rec['variables'] = [{'name': n, 'shape': list(s), 'class': t} for n, s, t in whosmat(p)[:32]]
        elif p.suffix.lower() == '.json':
            if rec['bytes'] <= 1024 * 1024:
                d = json.loads(p.read_text(encoding='utf-8-sig'))
                if isinstance(d, dict):
                    rec['keys'] = list(d)[:40]
                    rec['child_keys'] = {k: list(v)[:16] for k, v in d.items() if isinstance(v, dict)}
                    if 'objects' in d and isinstance(d['objects'], list) and d['objects']:
                        rec['object0_keys'] = list(d['objects'][0])[:30] if isinstance(d['objects'][0], dict) else []
                    rec['semantic_schema'] = ('annotated_camera_objects'
                        if 'camera_data' in d and 'objects' in d else 'json_keys_only')
                else:
                    rec['json_type'] = type(d).__name__
            else:
                rec['json_partial_text'] = raw[:2000].decode('utf-8', errors='replace')
        elif p.suffix.lower() in {'.txt', '.md', '.ini', '.cfg', '.py', '.pcd', '.ply', '.pfm'}:
            rec['text_prefix'] = raw[:2400].decode('utf-8', errors='replace')
        if raw.startswith(b'BLENDER'):
            rec['semantic_schema'] = 'blender_scene_binary_header'
        if p.suffix.lower() == '.pfm' and raw[:2] in (b'Pf', b'PF'):
            rec['semantic_schema'] = 'pfm_float_image'
        if p.suffix.lower() == '.pcd' and b'FIELDS' in raw:
            rec['semantic_schema'] = 'pcd_point_cloud_header'
        if p.suffix.lower() == '.py' and b'import ' in raw:
            rec['semantic_schema'] = 'python_source'
        if p.suffix.lower() == '.mpdat':
            rec['semantic_schema'] = 'mpdat_binary_present_coordinates_not_decoded_here'
    except Exception as ex:
        rec['error'] = f'{type(ex).__name__}: {ex}'
    return rec


def load_proxy(p, maxside=1200, fixed_page=None):
    p = Path(p); rec = {'path': str(p), 'file_bytes': p.stat().st_size}
    if p.suffix.lower() in {'.tif', '.tiff'}:
        with tifffile.TiffFile(p) as tf:
            n = len(tf.pages)
            index = n // 2 if fixed_page is None else int(fixed_page)
            if not 0 <= index < n:
                raise ValueError(f'Fixed page {index} outside {n} pages')
            page = tf.pages[index]
            rec.update(pages=n, page_index0=index, page_shape=list(page.shape), dtype=str(page.dtype),
                       page_semantics='deterministic_2D_proxy_not_physical_center')
            im = page.asarray()
    elif p.suffix.lower() == '.avi':
        cap = cv2.VideoCapture(str(p))
        rec.update(video_frames_reported=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                   fps_reported=float(cap.get(cv2.CAP_PROP_FPS)), video_frame_index0=0)
        ok, im = cap.read(); cap.release()
        if not ok:
            raise ValueError('Cannot decode the first AVI frame')
        rec.update(dtype=str(im.dtype), pages=1)
    else:
        with Image.open(p) as pi:
            im = np.asarray(pi)
            rec.update(pages=int(getattr(pi, 'n_frames', 1)), dtype=str(im.dtype), format=pi.format)
    if im.ndim == 3 and im.shape[-1] in (3, 4):
        im = cv2.cvtColor(im[:, :, :3], cv2.COLOR_RGB2GRAY)
    if im.ndim != 2:
        raise ValueError(f'Unsupported image shape {im.shape}; no guessed angular reshape')
    rec['shape_hw'] = list(im.shape)
    if im.dtype not in (np.uint8,np.uint16,np.int16,np.float32,np.float64):
        # Pillow exposes some high-bit PNGs as int32, unsupported by AREA resize.
        # Casting for the semantic proxy preserves the values; source dtype stays recorded.
        rec['resize_dtype_cast']=str(im.dtype)+'->float32'
        im=im.astype(np.float32)
    scale = min(1., maxside / max(im.shape))
    out_wh = (max(1, int(round(im.shape[1]*scale))), max(1, int(round(im.shape[0]*scale))))
    scaled = cv2.resize(im, out_wh, interpolation=cv2.INTER_AREA) if scale < 1 else im.copy()
    finite = scaled[np.isfinite(scaled)]
    if not len(finite):
        raise ValueError('All pixels nonfinite')
    lo, hi = np.percentile(finite, [1, 99.5])
    im8 = np.rint(np.clip((scaled.astype(float)-lo) / max(float(hi-lo), 1e-12), 0, 1)*255).astype(np.uint8)
    rec.update(probe_shape_hw=list(im8.shape), resize_scale_xy=[out_wh[0]/im.shape[1],out_wh[1]/im.shape[0]],
               intensity_p1_p995=[float(lo), float(hi)], normalization='p1_p99.5_per_image',
               image_std8=float(im8.std()))
    return im8, rec


def detect(im8, sb=True, patterns=None):
    patterns = PATTERNS if patterns is None else [tuple(p) for p in patterns]
    attempts = []; hit = None
    if min(im8.shape) < 100 or im8.std() < 3:
        return None, [{'method':'skip','reason':'small_image_or_nearly_constant'}]
    for sz in patterns:
        try:
            ok, c = cv2.findChessboardCorners(im8, sz, cv2.CALIB_CB_FAST_CHECK | cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
            attempts.append({'method':'classic_fast_check','pattern_wh':list(sz),'ok':bool(ok)})
            if ok:
                c = cv2.cornerSubPix(im8, c, (5,5), (-1,-1),
                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4))
                hit = {'method':'classic_subpix','pattern_wh':list(sz),'corners_proxy_xy':c.reshape(-1,2)}
                break
        except cv2.error as ex:
            attempts.append({'method':'classic_fast_check','pattern_wh':list(sz),'error':str(ex)[:180]})
    if hit is None and sb:
        for sz in patterns:
            try:
                ok, c = cv2.findChessboardCornersSB(im8, sz, cv2.CALIB_CB_NORMALIZE_IMAGE)
                attempts.append({'method':'SB','pattern_wh':list(sz),'ok':bool(ok)})
                if ok:
                    hit = {'method':'SB','pattern_wh':list(sz),'corners_proxy_xy':c.reshape(-1,2)}
                    break
            except cv2.error as ex:
                attempts.append({'method':'SB','pattern_wh':list(sz),'error':str(ex)[:180]})
    return hit, attempts


def _detect_subprocess(connection, im8, sb, patterns):
    cv2.setNumThreads(1)
    try:connection.send(detect(im8,sb,patterns))
    except Exception as ex:connection.send((None,[{'method':'detector_process_error','error':str(ex)}]))
    finally:connection.close()


def detect_bounded(im8, sb=True, patterns=None, timeout=25):
    # Some texture/white sensor images make classic OpenCV chess search spend
    # minutes in C++. A private child permits a hard bound without disturbing
    # another agent's processes or misreporting a timeout as a negative result.
    context=multiprocessing.get_context('spawn')
    receiver,sender=context.Pipe(duplex=False)
    proc=context.Process(target=_detect_subprocess,args=(sender,im8,sb,patterns),daemon=True)
    proc.start();sender.close()
    if receiver.poll(timeout):
        result=receiver.recv();proc.join(2)
    else:
        result=(None,[{'method':'timed_out','seconds':timeout,'interpretation':'unresolved_not_negative'}])
    if proc.is_alive():proc.terminate();proc.join(2)
    receiver.close()
    return result


def examine_root(task):
    cv2.setNumThreads(1)
    root = task['root']; rid = tag(root)
    rec = {'root':root, 'exists':Path(root).exists(), 'is_directory':Path(root).is_dir(),
           'indexed_directory_count':len(task['directories']), 'images':[], 'metadata':[], 'directory_scans':[]}
    if not rec['is_directory']:
        rec['current_category'] = 'missing_or_unresolved_root' if not rec['exists'] else 'non_directory_root'
        return rec
    indexed = task['directories']
    dirs = sorted(indexed, key=lambda d:(-dir_score(d['path']),norm(d['path'])))
    selected_dirs = [root] + [d['path'] for d in dirs[:7] if norm(d['path']) != norm(root)]
    # Bounded live breadth-first discovery also reaches schemas missing from old inventory.
    frontier = [(root,0)]; live_dirs = []
    while frontier and len(live_dirs) < 14:
        p, level = frontier.pop(0)
        entries, truncated, error = bounded_entries(p, 96)
        rec['directory_scans'].append({'path':p,'entries_examined':len(entries),'truncated':truncated,'error':error})
        live_dirs.append((p,entries))
        if level < 3:
            sub = sorted([e['path'] for e in entries if e['is_dir']], key=lambda p:(-dir_score(p),norm(p)))
            frontier.extend((p,level+1) for p in sub[:8])
    for p,_ in live_dirs:
        if p not in selected_dirs and len(selected_dirs) < 16:
            selected_dirs.append(p)
    entries_by_dir = {norm(p): entries for p,entries in live_dirs}
    candidates = []; metadata = []; suffix_counts = collections.Counter()
    for p in selected_dirs:
        entries = entries_by_dir.get(norm(p))
        if entries is None:
            entries, tr, er = bounded_entries(p,256)
            rec['directory_scans'].append({'path':p,'entries_examined':len(entries),'truncated':tr,'error':er})
        for e in entries:
            if e['is_dir']: continue
            ext = Path(e['path']).suffix.lower(); suffix_counts[ext] += 1
            if ext in IM_EXT and image_score(e['path']) >= 0:
                candidates.append(e['path'])
            if ext in META_EXT:
                metadata.append(e['path'])
    # Add the exact indexed representative, even if lexicographically beyond scan cap.
    for d in dirs[:12]:
        q = (d.get('stack_probe') or {}).get('path') or (d.get('bmp_header_probe') or {}).get('path')
        if q and Path(q).exists() and image_score(q)>=0:
            candidates.append(q)
        for s in d.get('samples',[])[:1]:
            q=s.get('public')
            if q and Path(q).exists() and image_score(q)>=0: candidates.append(q)
    candidates = sorted(set(candidates), key=lambda p:(-dir_score(str(Path(p).parent)), -image_score(p), norm(p)))
    # At most three representative images per root, no full recursive image scan.
    chosen=[]; perdir=collections.Counter()
    for p in candidates:
        dp=norm(Path(p).parent)
        if perdir[dp]>=2:continue
        chosen.append(p);perdir[dp]+=1
        if len(chosen)==3:break
    if len(chosen)<3:
        chosen.extend(p for p in candidates if p not in chosen and len(chosen)<3)
    for j,p in enumerate(chosen):
        try:
            im, probe=load_proxy(p)
            # SB is justified for board/calibration selection and all single-view candidates.
            hit, attempts=detect_bounded(im,sb=dir_score(str(Path(p).parent))>=50 or len(candidates)<12)
            probe['detection_attempts']=attempts;probe['checkerboard_detected']=hit is not None
            if hit is not None:
                probe['pattern_wh']=hit['pattern_wh'];probe['detector']=hit['method']
                probe['corner_count']=len(hit['corners_proxy_xy'])
                probe['corners_proxy_xy']=hit['corners_proxy_xy'].tolist()
                overlay=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR)
                cv2.drawChessboardCorners(overlay,tuple(hit['pattern_wh']),hit['corners_proxy_xy'].astype(np.float32).reshape(-1,1,2),True)
            else: overlay=im
            target=OUT/'representatives'/f'{rid}_{j}.png';target.parent.mkdir(parents=True,exist_ok=True)
            cv2.imwrite(str(target),overlay);probe['representative_png']=str(target)
            rec['images'].append(probe)
        except Exception as ex:
            rec['images'].append({'path':p,'error':f'{type(ex).__name__}: {ex}'})
    mscore=lambda p:(0 if Path(p).suffix.lower() in {'.json','.ini','.cfg','.md','.mat','.blend'} else 1,
                     0 if re.search(r'calib|camera|config|param|readme|info',Path(p).name,re.I) else 1,norm(p))
    metas=sorted(set(metadata+task.get('metadata_paths',[])),key=mscore)
    rec['metadata']=[small_metadata(p) for p in metas[:6] if Path(p).is_file()]
    rec['examined_suffix_counts']=dict(suffix_counts)
    rec['image_candidates_in_bounded_scope']=len(candidates)
    rec['probe_limitations']=['At most three representative images; negative detection does not exclude other boards.',
        'Page floor(n/2) is only a deterministic 2D proxy; angular order and physical center are not inferred.',
        'Directory names only prioritized probes; hardware, focus, board material and metric pitch remain unbound.']
    return rec


def source_relations(roots):
    relations=collections.defaultdict(list)
    rlist=[x['root'] for x in roots]
    e05=read_json(RUNS_ROOT / 'calibration/20260930_all_sl/camera_observations.json')
    e27=read_json(RUNS_ROOT / 'calibration/20261009_historical_intrinsic_models/summary.json')
    e27ids={d['dataset'] for d in e27['datasets']}
    for d in e05['datasets']:
        paths={d['root'],d.get('centerMat','')}
        for f in d.get('poses',[]):
            for k in ['sourceFile','raw81SourceFile']:
                if f.get(k):paths.add(f[k])
        for r in rlist:
            hits=sorted(p for p in paths if p and under(p,r))
            if hits:
                relations[norm(r)].append({'experiment':'E05/E27' if d['dataset'] in e27ids else 'E05',
                    'work_group':d['dataset'],'source_path_examples':hits[:3],
                    'relation':'exact_ancestor_of_saved_input_path','input_path_count':len(hits)})
    manifest=read_json(RUNS_ROOT / 'calibration/20261009_sl_native_residual_all_history/input_manifest.json')
    bygroup=collections.defaultdict(set)
    gray_examples=collections.defaultdict(list)
    for row in manifest:
        for p in [row.get('gray',''),*row.get('xyz_paths',[])]:
            if p:bygroup[row['group_id']].add(p)
        if row.get('gray') and len(gray_examples[row['group_id']])<3:
            gray_examples[row['group_id']].append(row['gray'])
    # Decode manifests bind E/H observations to actual raw paths, without a date guess.
    for group,examples in gray_examples.items():
        for gray in examples:
            source=resolve_runtime_path(gray).with_name(Path(gray).stem+'_source.json')
            if source.exists():
                d=read_json(source).get('source',{})
                for key in ['source_mpdat','source_directory']:
                    if d.get(key):bygroup[group].add(d[key])
    for group,paths in bygroup.items():
        for r in rlist:
            hits=sorted(p for p in paths if under(p,r))
            if hits:relations[norm(r)].append({'experiment':'E29','work_group':group,
                    'source_path_examples':hits[:3],'relation':'exact_ancestor_of_saved_or_decode_manifest_input_path','input_path_count':len(hits)})
    rawinv=read_json(RUNS_ROOT / 'calibration/20260930_all_sl/source_inventory.json')
    for d in rawinv.get('raw_groups',[]):
        for r in rlist:
            if not under(d.get('root',''),r):continue
            if any(q['experiment']=='E29' and q['work_group'].split('/')[0]==d['id'] for q in relations[norm(r)]):continue
            examples=[s['source_mpdat'] for s in d.get('samples',[])[:3] if s.get('source_mpdat')]
            cache_examples=[c['gray'] for s in d.get('samples',[])[:3] for c in s.get('existing_cache_candidates',[]) if c.get('gray')]
            relations[norm(r)].append({'experiment':'E05_source_inventory','work_group':'raw_inventory_'+d['id'],
                'source_path_examples':examples,'candidate_cache_examples':cache_examples[:3],
                'relation':'raw_source_in_inventory_cache_correspondence_not_independently_proven',
                'boundary':'Raw source examined; cached counterpart is a candidate, not a proven common observation.'})
    for name,p in [('20240925','D:/BBNC/Dataset/20240925'),('20241120','D:/BBNC/Dataset/20241120/checkboard')]:
        for r in rlist:
            if under(p,r):relations[norm(r)].append({'experiment':'E23','work_group':'unbound_2D_'+name,
                'source_path_examples':[p],'relation':'explicit_E23_2D_input_directory','hardware_identity':'unbound'})
    return relations


def classify(rec, relations, old):
    if not rec['exists']:return 'missing_or_unresolved_root'
    if not rec['is_directory']:return 'non_directory_root'
    if relations:
        if all(x['relation']=='raw_source_in_inventory_cache_correspondence_not_independently_proven' for x in relations):
            return 'raw_source_in_inventory_pairing_pending'
        return 'linked_existing_work_group'
    ims=[p for p in rec.get('images',[]) if 'error' not in p]
    metas=rec.get('metadata',[]);ext=rec.get('examined_suffix_counts',{})
    if any(p.get('checkerboard_detected') for p in ims):return '2D_checkerboard_candidate'
    schema={m.get('semantic_schema') for m in metas}
    if 'blender_scene_binary_header' in schema:return 'synthetic_scene_support'
    if 'annotated_camera_objects' in schema:return 'camera_object_annotation_dataset'
    if any(p.get('pages',1)>1 and min(p.get('shape_hw',[0,0]))>=128 for p in ims):return 'multi_page_image_domain_unmapped'
    if ext.get('.mpdat') or any(m.get('suffix')=='.mpdat' for m in metas):return 'SL_binary_or_paired_raw_candidate'
    if 'pcd_point_cloud_header' in schema:return 'point_cloud_image_candidate'
    if any(min(p.get('shape_hw',[9999,9999]))<128 for p in ims):return 'small_image_domain_semantics_unbound'
    if ext.get('.raw') or ext.get('.avi') or ext.get('.bmp'):return 'raw_or_video_image_domain_unbound'
    if 'python_source' in schema and not ims:return 'software_support_with_schema'
    if 'pfm_float_image' in schema:return 'stereo_float_reference_dataset'
    if ims:return '2D_image_domain_board_unconfirmed'
    if ext or metas:return 'evidence_insufficient_no_decoded_image'
    if rec.get('directory_scans') and all(not s.get('entries_examined') and not s.get('error') for s in rec['directory_scans']):return 'empty_within_bounded_scan'
    return 'evidence_insufficient_or_access_error'


def export_csv(path, rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
        for r in rows:writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})


def probe_main(workers=4):
    OUT.mkdir(parents=True,exist_ok=True)
    # Parent merges this experiment back into the shared matrix. Preserve the
    # original 204/96 scope so a later rerun does not silently change its cohort.
    scope_snapshot=OUT/'input_root_reconciliation_snapshot.json'
    if scope_snapshot.exists():roots=read_json(scope_snapshot)
    else:
        roots=read_json(ROOT/'docs/calibration/coverage_matrix.json')['root_reconciliation']
        dump(scope_snapshot,roots)
    directories=[];assets=[]
    for sub in ['inventory','hdrive_inventory']:
        directories+=read_json(INV/sub/'directories.json')
        assets+=read_json(INV/sub/'assets.json')+read_json(INV/sub/'evidence_files.json')
    byroot=collections.defaultdict(list)
    for d in directories:byroot[norm(d['root'])].append(d)
    metas=collections.defaultdict(list)
    for a in assets:
        if a.get('path'):metas[norm(a.get('root',''))].append(a['path'])
    unknown=[r for r in roots if r.get('category')=='unclassified' or r.get('family_ids')==['unclassified']]
    live_top=[];new=[];oldset={norm(r['root']) for r in roots}
    for top in ['D:/BBNC/Dataset','E:/rawdata','H:/']:
        entries,tr,er=bounded_entries(top,2048)
        live_top.append({'root':top,'entries':entries,'truncated':tr,'error':er})
        new.extend({'root':e['path'],'kind':'directory' if e['is_dir'] else 'file','source_top':top}
                   for e in entries if norm(e['path']) not in oldset)
    dump(OUT/'top_level_refresh.json',live_top)
    tasks=[{'root':r['root'],'directories':byroot[norm(r['root'])],
            'metadata_paths':metas[norm(r['root'])]} for r in unknown]
    # New directories receive the same bounded examination; loose archives only header presence.
    tasks += [{'root':r['root'],'directories':[],'metadata_paths':[]} for r in new if r['kind']=='directory']
    records={};pending=[]
    for task in tasks:
        p=OUT/'roots'/f'{tag(task["root"])}.json'
        if p.exists():records[norm(task['root'])]=read_json(p)
        else:pending.append(task)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(examine_root,t):t for t in pending}
        for fut in concurrent.futures.as_completed(futures):
            t=futures[fut]
            try:r=fut.result()
            except Exception as ex:r={'root':t['root'],'exists':Path(t['root']).exists(),'is_directory':Path(t['root']).is_dir(),'images':[],'metadata':[],'error':str(ex)}
            records[norm(t['root'])]=r;dump(OUT/'roots'/f'{tag(t["root"])}.json',r)
            print('PROBED',t['root'],'images',len(r['images']),'checker',sum(bool(p.get('checkerboard_detected')) for p in r['images']),flush=True)
    relations=source_relations(roots+[{'root':r['root']} for r in new])
    updates=[]
    for old in roots:
        r=old['root'];rec=records.get(norm(r))
        oldunknown=old in unknown
        if rec is None:rec={'root':r,'exists':Path(r).exists(),'is_directory':Path(r).is_dir(),'images':[],'metadata':[],
                            'probe_scope':'classified root: live exists + saved-source relations, no new representative image probe'}
        rel=relations[norm(r)]
        category=classify(rec,rel,old) if oldunknown else ('missing_or_unresolved_root' if not rec['exists'] else old.get('category','previously_classified'))
        groups=list(dict.fromkeys(x['work_group'] for x in rel))
        if not groups and oldunknown and category=='2D_checkerboard_candidate':groups=['unbound_2D_'+tag(r)]
        row={'root':r,'previous_category':old.get('category'),'previous_family_ids':old.get('family_ids',[]),
             'was_unclassified':oldunknown,'exists':rec['exists'],'is_directory':rec['is_directory'],
             'current_category':category,'work_group_suggestions':groups,'source_relations':rel,
             'representative_evidence_json':str(OUT/'roots'/f'{tag(r)}.json') if oldunknown else None,
             'representative_image_count':len(rec.get('images',[])),
             'detected_checkerboard_images':sum(bool(p.get('checkerboard_detected')) for p in rec.get('images',[])),
             'gaps':list(rec.get('probe_limitations',[])) if oldunknown else ['Prior classification retained; this pass only checks live existence and exact saved-input path relations.'],
             'inherited_file_counts_not_rescanned':old.get('observed_file_counts',{}),
             'full_root_negative_board_claim':False}
        if rel:row['gaps'].append('Binding establishes source work-group membership, not camera/focus/board-material identity.')
        row.update(classification=category,representative_evidence={
            'probe_json':row['representative_evidence_json'],'source_relations':rel,
            'images':[{'path':p['path'],'shape_hw':p.get('shape_hw'),'pages':p.get('pages'),
                       'checkerboard_detected':p.get('checkerboard_detected',False)} for p in rec.get('images',[])]},
            remaining_gap=row['gaps'],suggested_family_ids=groups or row['previous_family_ids'])
        updates.append(row)
    newrows=[]
    for row in new:
        rec=records.get(norm(row['root']))
        rel=relations[norm(row['root'])]
        if rec:category=classify(rec,rel,{})
        elif row['kind']=='file':category='loose_file_or_archive_not_dataset_root'
        else:category='evidence_insufficient'
        newrows.append({**row,'current_category':category,'source_relations':rel,
            'representative_evidence_json':str(OUT/'roots'/f'{tag(row["root"])}.json') if rec else None})
    dump(OUT/'root_reconciliation_updates.json',updates)
    dump(OUT/'new_top_level_entries.json',newrows)
    export_csv(OUT/'root_reconciliation_updates.csv',updates)
    export_csv(OUT/'new_top_level_entries.csv',newrows)
    selected=[r for r in updates if r['was_unclassified']]
    summary={'protocol':{'old_roots':len(roots),'previously_unclassified':len(unknown),'max_images_per_root':3,
        'directory_scan_caps':{'root_discovery_dirs':14,'BFS_entries_each':96,'selected_dir_entries':256},
        'patterns_wh':PATTERNS,'unknown_angular_semantics':'No page ordering or physical center is inferred.',
        'normalization':'resize at most1200 side and p1/p99.5 for semantic detection only, not metrology.',
        'negative_detection':'Never interpreted as whole-root absence of checkerboards.'},
        'root_counts':dict(collections.Counter(r['current_category'] for r in selected)),
        'unknown_existing':sum(r['exists'] for r in selected),'unknown_missing':sum(not r['exists'] for r in selected),
        'roots_with_checker_detections':sum(r['detected_checkerboard_images']>0 for r in selected),
        'old_unknown_linked_existing_work_group':sum(r['current_category']=='linked_existing_work_group' for r in selected),
        'old_unknown_raw_inventory_pairing_pending':sum(r['current_category']=='raw_source_in_inventory_pairing_pending' for r in selected),
        'old_unknown_any_saved_source_relation':sum(bool(r['source_relations']) for r in selected),
        'new_top_level_entries':len(newrows),'new_directories':sum(r['kind']=='directory' for r in newrows),
        'decoded_images':sum('shape_hw' in p for r in records.values() for p in r['images']),
        'image_probe_errors':sum('error' in p for r in records.values() for p in r['images']),
        'old_unknown_representative_images':sum(r['representative_image_count'] for r in selected)}
    dump(OUT/'summary.json',summary)
    print('SUMMARY',json.dumps(summary,ensure_ascii=False),flush=True)


def objp(pattern):
    a=np.zeros((pattern[0]*pattern[1],3),np.float32)
    a[:,:2]=np.mgrid[0:pattern[0],0:pattern[1]].T.reshape(-1,2)
    return a


def calibrate(objects, images, wh, variant):
    flags=cv2.CALIB_USE_LU|cv2.CALIB_FIX_K3|cv2.CALIB_ZERO_TANGENT_DIST
    if variant=='pinhole':flags|=cv2.CALIB_FIX_K1|cv2.CALIB_FIX_K2
    return cv2.calibrateCamera(objects,images,wh,None,None,flags=flags,
        criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,100,1e-9))


def kd_main(limit=4,cap=24):
    records=[read_json(p) for p in sorted((OUT/'roots').glob('*.json'))]
    candidates=[]
    for r in records:
        for p in r.get('images',[]):
            if p.get('checkerboard_detected') and p.get('pattern_wh'):
                parent=Path(p['path']).parent
                if any(t in norm(parent) for t in ['20240925','20241120','20251223','20260318','20260418','20250414','/tmp/']):continue
                if not any(norm(parent)==norm(c['directory']) for c in candidates):
                    candidates.append({'root':r['root'],'directory':str(parent),'pattern_wh':p['pattern_wh'],
                        'page_index0':p.get('page_index0'), 'size_hw':p['shape_hw'],'pages':p.get('pages',1)})
    # Prefer genuine single-page LF-only candidates; keep optical domains separate.
    candidates.sort(key=lambda c:(c['pages']>1,-dir_score(c['directory']),norm(c['directory'])))
    dump(OUT/'2d_kd_candidate_directories.json',candidates)
    all_results=[];success=0
    for c in candidates:
        if success>=limit:break
        entries,tr,er=bounded_entries(c['directory'],512)
        files=sorted([e['path'] for e in entries if not e['is_dir'] and Path(e['path']).suffix.lower() in IM_EXT- {'.avi'} and image_score(e['path'])>=0],key=norm)
        if len(files)<8:continue
        # Even deterministic subset of at most24 files; selection precedes detection/error.
        indices=np.unique(np.linspace(0,len(files)-1,min(cap,len(files))).round().astype(int))
        selected=[files[i] for i in indices];rid=tag(c['directory']);work=OUT/'kd_2d'/rid;work.mkdir(parents=True,exist_ok=True)
        if (work/'summary.json').exists():
            s=read_json(work/'summary.json');all_results.append(s);success+=s.get('status')=='complete';continue
        observations=[]; failures=[];wh=None
        for p in selected:
            try:
                im,meta=load_proxy(p,maxside=1600,fixed_page=c['page_index0'])
                if meta['shape_hw']!=c['size_hw'] or meta.get('pages')!=c['pages']:
                    failures.append({'path':p,'reason':'different image domain or page count'});continue
                hit,attempts=detect(im,sb=True,patterns=[c['pattern_wh']])
                if hit is None:failures.append({'path':p,'reason':'fixed-pattern detector failed'});continue
                # Calibration stays in the decoded fixed resized image domain, avoiding
                # pretending semantic proxy detections are full-resolution metrology.
                wh=(im.shape[1],im.shape[0]);xy=hit['corners_proxy_xy'].astype(np.float32).reshape(-1,1,2)
                observations.append({'path':p,'xy':xy,'resize_scale_xy':meta['resize_scale_xy'],'detector':hit['method']})
            except Exception as ex:failures.append({'path':p,'reason':str(ex)})
        meta={**c,'selected_before_detection':selected,'selected_count':len(selected),'valid_frames':len(observations),
              'failed_frames':failures,'unit_grid_pitch':True,'metric_scale':'unknown_not_estimated',
              'hardware_identity':'unbound','angular_page_identity':'deterministic proxy, not physically established center',
              'pixel_domain':'fixed resized image, zero-based OpenCV coordinates','image_wh':wh,
              'detector_paths':[{'path':o['path'],'method':o['detector'],'resize_scale_xy':o['resize_scale_xy']} for o in observations],
              'source_directory_entries_truncated':tr}
        if len(observations)<8:
            meta['status']='insufficient_fixed_domain_checkerboards';dump(work/'summary.json',meta);all_results.append(meta);continue
        x=[o['xy'] for o in observations];o=[objp(c['pattern_wh']) for _ in x]
        np.savez_compressed(work/'observations.npz',xy=np.stack(x),source_paths=np.array([q['path'] for q in observations]),pattern_wh=c['pattern_wh'],image_wh=wh)
        results=[]
        for variant in ['pinhole','radial2']:
            try:
                rms,K,D,rv,tv=calibrate(o,x,wh,variant)
                folds=[]
                for i in range(len(x)):
                    train=[j for j in range(len(x)) if j!=i]
                    frms,fK,fD,_,_=calibrate([o[j] for j in train],[x[j] for j in train],wh,variant)
                    ok,r,t=cv2.solvePnP(o[i],x[i],fK,fD)
                    if not ok:raise RuntimeError('Held-out solvePnP failed')
                    pr,_=cv2.projectPoints(o[i],r,t,fK,fD)
                    hrms=float(np.sqrt(np.mean(np.sum((pr-x[i])**2,axis=2))))
                    folds.append({'held_source':observations[i]['path'],'fx':float(fK[0,0]),'fy':float(fK[1,1]),
                        'train_sources':[observations[j]['path'] for j in train],
                        'cx':float(fK[0,2]),'cy':float(fK[1,2]),'train_rms_px':float(frms),'held_pose_reprojection_rms_px':hrms})
                arr=lambda k:np.array([f[k] for f in folds])
                results.append({'variant':variant,'full_fit_rms_px':float(rms),'K':K.tolist(),'D':D.ravel().tolist(),
                    'loo_fx_std_pct':float(100*arr('fx').std()/abs(arr('fx').mean())),
                    'loo_pp_std_px':[float(arr(k).std()) for k in ['cx','cy']],
                    'loo_held_pose_rms_median_px':float(np.median(arr('held_pose_reprojection_rms_px'))),
                    'loo_held_pose_rms_max_px':float(np.max(arr('held_pose_reprojection_rms_px'))),'folds':folds})
            except Exception as ex:results.append({'variant':variant,'error':str(ex)})
        meta.update(status='complete',results=results)
        dump(work/'summary.json',meta);all_results.append(meta);success+=1
        print('KD',c['directory'],'N',len(x),'RESULT',[(r['variant'],r.get('full_fit_rms_px'),r.get('loo_fx_std_pct')) for r in results],flush=True)
    dump(OUT/'2d_kd_summary.json',all_results)
    export_csv(OUT/'2d_kd_summary.csv',[{'directory':r['directory'],'status':r['status'],'valid_frames':r['valid_frames'],
        'pattern_wh':r['pattern_wh'],'page_index0':r['page_index0'],**{k:v for k,v in q.items() if k not in ['folds','K','D']}}
        for r in all_results for q in r.get('results',[{}])])
    print('KD_COMPLETE',success,'attempted',len(all_results),flush=True)


def evaluate_2d_protocol(meta, observations, work):
    """Same two intrinsic models and LOO protocol as the first four directories."""
    work.mkdir(parents=True,exist_ok=True)
    if len(observations)<8:
        meta['status']='insufficient_fixed_domain_checkerboards';dump(work/'summary.json',meta)
        return meta
    x=[o['xy'] for o in observations];o=[objp(meta['pattern_wh']) for _ in x];wh=tuple(meta['image_wh'])
    np.savez_compressed(work/'observations.npz',xy=np.stack(x),source_paths=np.array([q['path'] for q in observations]),pattern_wh=meta['pattern_wh'],image_wh=wh)
    centers=np.array([a.reshape(-1,2).mean(0) for a in x]);pitches=[]
    for a in x:
        q=a.reshape(meta['pattern_wh'][1],meta['pattern_wh'][0],2)
        pitches.append(np.median(np.linalg.norm(np.diff(q,axis=1),axis=2)))
    meta['diversity_diagnostics']={'board_center_span_px':np.ptp(centers,axis=0).tolist(),
        'horizontal_grid_pitch_px_min_max':[float(min(pitches)),float(max(pitches))],
        'interpretation':'Image geometry diversity, not an independent pose/source classification.'}
    results=[]
    for variant in ['pinhole','radial2']:
        try:
            rms,K,D,_,_=calibrate(o,x,wh,variant);folds=[]
            for i in range(len(x)):
                train=[j for j in range(len(x)) if j!=i]
                frms,fK,fD,_,_=calibrate([o[j] for j in train],[x[j] for j in train],wh,variant)
                ok,r,t=cv2.solvePnP(o[i],x[i],fK,fD)
                if not ok:raise RuntimeError('Held-out solvePnP failed')
                pr,_=cv2.projectPoints(o[i],r,t,fK,fD)
                folds.append({'held_source':observations[i]['path'],'train_sources':[observations[j]['path'] for j in train],
                    'fx':float(fK[0,0]),'fy':float(fK[1,1]),'cx':float(fK[0,2]),'cy':float(fK[1,2]),
                    'train_rms_px':float(frms),'held_pose_reprojection_rms_px':float(np.sqrt(np.mean(np.sum((pr-x[i])**2,axis=2))))})
            arr=lambda k:np.array([f[k] for f in folds])
            results.append({'variant':variant,'full_fit_rms_px':float(rms),'K':K.tolist(),'D':D.ravel().tolist(),
                'loo_fx_std_pct':float(100*arr('fx').std()/abs(arr('fx').mean())),
                'loo_pp_std_px':[float(arr(k).std()) for k in ['cx','cy']],
                'loo_held_pose_rms_median_px':float(np.median(arr('held_pose_reprojection_rms_px'))),
                'loo_held_pose_rms_max_px':float(np.max(arr('held_pose_reprojection_rms_px'))),'folds':folds})
        except Exception as ex:results.append({'variant':variant,'error':str(ex)})
    meta.update(status='complete',results=results);dump(work/'summary.json',meta)
    return meta


def expand_kd(cap=24):
    """Finish the remaining already discovered directories, bounded per directory.

    AVI first frames and TIFF pages are separate protocols. If the three root
    probes already showed two grid patterns, both fixed patterns can be tested,
    with the same preselected files and no error-dependent pattern selection.
    """
    old=read_json(OUT/'2d_kd_summary.json')
    frozen=OUT/'initial_four_kd_protocols.json'
    if not frozen.exists():dump(frozen,old)
    initial=read_json(frozen)
    initial_by_dir={norm(x['directory']):x for x in initial}
    candidates=read_json(OUT/'2d_kd_candidate_directories.json')
    records=[read_json(p) for p in (OUT/'roots').glob('*.json')]
    # The positive 1018 representative lives in a two-file leaf. Two already
    # indexed siblings have >=8 files and can be checked without a new deep scan.
    indexed=read_json(INV/'inventory/directories.json')
    preexcluded=[]
    for d in indexed:
        if norm(d['root'])!='d:/bbnc/dataset/1018' or any(norm(c['directory'])==norm(d['path']) for c in candidates):continue
        entries,_,_=bounded_entries(d['path'],256)
        n=sum(not e['is_dir'] and Path(e['path']).suffix.lower() in IM_EXT for e in entries)
        if n>=8:candidates.append({'root':d['root'],'directory':d['path'],'pattern_wh':[11,8],
            'indexed_sibling_fixed_pattern_followup':True,'header_domain_split_required':True})
        else:preexcluded.append({'directory':d['path'],'source_image_files_in_bounded_scope':n,
            'selected_count':0,'status':'below8_source_files_no_KD_fit',
            'boundary':'Negative representatives do not establish absence of boards in the remaining files.'})
    outputs=list(initial);coverage=list(preexcluded)
    for c in candidates:
        directory=c['directory']
        if norm(directory) in initial_by_dir:
            r=initial_by_dir[norm(directory)]
            coverage.append({'directory':directory,'status':r['status'],'existing_first_batch_preserved':True,
                'selected_count':r['selected_count'],'valid_frames':r['valid_frames']});continue
        entries,tr,er=bounded_entries(directory,512)
        files=sorted([e['path'] for e in entries if not e['is_dir'] and Path(e['path']).suffix.lower() in IM_EXT and image_score(e['path'])>=0],key=norm)
        indices=np.unique(np.linspace(0,len(files)-1,min(cap,len(files))).round().astype(int)) if files else []
        selected=[files[i] for i in indices]
        patterns=[]
        for r in records:
            for p in r.get('images',[]):
                if norm(Path(p['path']).parent)==norm(directory) and p.get('checkerboard_detected'):
                    if p['pattern_wh'] not in patterns:patterns.append(p['pattern_wh'])
        if not patterns:patterns=[c['pattern_wh']]
        # Source suffix is part of the protocol: no averaging TIFFs mixed with
        # first AVI frames, even when image width/height happens to agree.
        per_suffix=collections.defaultdict(list)
        for p in selected:
            key=Path(p).suffix.lower()
            if c.get('header_domain_split_required') and key in {'.tif','.tiff'}:
                with tifffile.TiffFile(p) as tf:
                    page=tf.pages[len(tf.pages)//2]
                    key+='|'+str((len(tf.pages),tuple(page.shape),str(page.dtype)))
            per_suffix[key].append(p)
        coverage.append({'directory':directory,'source_image_files_in_bounded_scope':len(files),
            'selected_before_detection':selected,'selected_count':len(selected),'truncated':tr,'scan_error':er,
            'source_suffix_selected_counts':dict(collections.Counter(Path(p).suffix.lower() for p in selected)),
            'patterns_frozen_from_root_representatives':patterns})
        for profile_key,paths in sorted(per_suffix.items()):
            suffix=profile_key.split('|')[0]
            for pattern in patterns:
                rid=tag(directory+'|'+profile_key+'|'+str(pattern));work=OUT/'kd_2d_extended'/rid
                if (work/'summary.json').exists():
                    outputs.append(read_json(work/'summary.json'));continue
                observations=[];failures=[];domain=None
                for p in paths:
                    try:
                        # For each fixed suffix, page index is chosen once from
                        # the first file header and then held fixed for all files.
                        if domain is None:
                            _,h=load_proxy(p,maxside=1600)
                            domain={'shape_hw':h['shape_hw'],'pages':h.get('pages',1),
                                    'page_index0':h.get('page_index0'),'dtype':h['dtype']}
                        im,h=load_proxy(p,maxside=1600,fixed_page=domain['page_index0'])
                        if h['shape_hw']!=domain['shape_hw'] or h.get('pages',1)!=domain['pages'] or h['dtype']!=domain['dtype']:
                            failures.append({'path':p,'reason':'mixed_shape_pagecount_or_dtype','actual_header':h});continue
                        hit,attempts=detect_bounded(im,sb=True,patterns=[pattern])
                        if hit is None:
                            failures.append({'path':p,'reason':'fixed_pattern_detection_failed_or_timed_out','attempts':attempts});continue
                        observations.append({'path':p,'xy':hit['corners_proxy_xy'].astype(np.float32).reshape(-1,1,2),
                            'resize_scale_xy':h['resize_scale_xy'],'detector':hit['method'],
                            'image_wh':(im.shape[1],im.shape[0]),'first_video_frame':suffix=='.avi'})
                    except Exception as ex:failures.append({'path':p,'reason':str(ex)})
                meta={'root':c['root'],'directory':directory,'source_suffix':suffix,'pattern_wh':pattern,
                    'header_profile_key':profile_key,'indexed_sibling_fixed_pattern_followup':c.get('indexed_sibling_fixed_pattern_followup',False),
                    'page_index0':domain['page_index0'] if domain else None,'pages':domain['pages'] if domain else None,
                    'size_hw':domain['shape_hw'] if domain else None,'source_dtype':domain['dtype'] if domain else None,
                    'image_wh':observations[0]['image_wh'] if observations else None,
                    'selected_before_detection':paths,'selected_count':len(paths),'valid_frames':len(observations),'failed_frames':failures,
                    'unit_grid_pitch':True,'metric_scale':'unknown_not_estimated','hardware_identity':'unbound',
                    'angular_page_identity':'AVI first frame or fixed TIFF page proxy, neither a claimed physical center',
                    'pixel_domain':'fixed resized image, zero-based OpenCV coordinates','source_directory_entries_truncated':tr,
                    'detector_paths':[{'path':o['path'],'method':o['detector'],'resize_scale_xy':o['resize_scale_xy']} for o in observations],
                    'directory_selection_total':len(selected),'same_source_files_other_pattern_protocol':'Not independent samples.'}
                r=evaluate_2d_protocol(meta,observations,work);outputs.append(r)
                print('KD_EXTENDED',directory,suffix,pattern,'selected',len(paths),'valid',len(observations),
                    [(q['variant'],q.get('full_fit_rms_px'),q.get('loo_fx_std_pct')) for q in r.get('results',[])],flush=True)
    dump(OUT/'2d_kd_summary.json',outputs);dump(OUT/'2d_kd_directory_coverage.json',coverage)
    export_csv(OUT/'2d_kd_summary.csv',[{'directory':r['directory'],'status':r['status'],'valid_frames':r['valid_frames'],
        'selected_count':r['selected_count'],'source_suffix':r.get('source_suffix'),'pattern_wh':r['pattern_wh'],
        'page_index0':r['page_index0'],**{k:v for k,v in q.items() if k not in ['folds','K','D']}}
        for r in outputs for q in r.get('results',[{}])])
    unchanged=all(next(x for x in outputs if norm(x['directory'])==norm(r['directory']))==r for r in initial)
    dump(OUT/'initial_four_unchanged_anchor.json',{'initial_directory_results_preserved_exactly':unchanged,
        'initial_successful_directories':sum(x['status']=='complete' for x in initial),'initial_attempted_directories':len(initial)})
    assert unchanged


def partial_grid_followup():
    """Predefined secondary observer for the cropped E0610/E0611 boards.

    CALIB_CB_LARGER returns an observed corner lattice and its metadata shape.
    The same 8x5 contiguous subgrid is used in every image. Its origin need not
    be the same physical square for K-only calibration with an independent
    per-image pose. It MUST NOT be reused for common-frame SL/LF extrinsics.
    """
    results=read_json(OUT/'2d_kd_summary.json');plans=[];seen=set()
    for r in results:
        if not any('/'+d+'/' in norm(r['directory']) for d in ['20250610','20250611']):continue
        key=(norm(r['directory']),r.get('source_suffix'))
        if key in seen:continue
        seen.add(key);plans.append(r)
    prior=[r for r in results if r.get('observer_protocol')!='SB_LARGER_fixed_8x5_subgrid']
    for p in plans:
        work=OUT/'kd_2d_partial'/tag(p['directory']+'|'+str(p.get('source_suffix'))+'|partial8x5')
        if (work/'summary.json').exists():prior.append(read_json(work/'summary.json'));continue
        obs=[];failures=[];grids=[]
        for path in p['selected_before_detection']:
            try:
                im,h=load_proxy(path,maxside=1600,fixed_page=p['page_index0'])
                ok,c,m=cv2.findChessboardCornersSBWithMeta(im,(8,5),cv2.CALIB_CB_NORMALIZE_IMAGE|cv2.CALIB_CB_LARGER)
                if not ok or c is None or m is None:
                    failures.append({'path':path,'reason':'SB_LARGER failed'});continue
                if len(c)!=m.size:raise ValueError('Metadata/corner shape mismatch')
                lattice=c.reshape(m.shape[0],m.shape[1],2)
                transposed=False
                if lattice.shape[1]<8 and lattice.shape[0]>=8 and lattice.shape[1]>=5:
                    lattice=lattice.transpose(1,0,2);transposed=True
                if lattice.shape[0]<5 or lattice.shape[1]<8 or not np.isfinite(lattice).all():
                    failures.append({'path':path,'reason':'Observed lattice too small or nonfinite','metadata_shape':list(m.shape)});continue
                xy=np.ascontiguousarray(lattice[:5,:8].reshape(-1,1,2),np.float32)
                grids.append({'path':path,'observed_meta_shape_rc':list(m.shape),'transposed':transposed,
                    'selected_subgrid_rc':[5,8],'physical_origin_identity':'not_established_not_required_for_independent_2D_poses'})
                obs.append({'path':path,'xy':xy,'resize_scale_xy':h['resize_scale_xy'],'detector':'SB_LARGER_fixed_8x5_subgrid',
                    'image_wh':(im.shape[1],im.shape[0])})
            except Exception as ex:failures.append({'path':path,'reason':str(ex)})
        meta={k:p[k] for k in ['root','directory','source_suffix','page_index0','pages','size_hw','source_dtype',
            'selected_before_detection','selected_count','unit_grid_pitch','metric_scale','hardware_identity','angular_page_identity',
            'pixel_domain','source_directory_entries_truncated','directory_selection_total'] if k in p}
        meta.update(pattern_wh=[8,5],observer_protocol='SB_LARGER_fixed_8x5_subgrid',image_wh=obs[0]['image_wh'] if obs else None,
            valid_frames=len(obs),failed_frames=failures,observed_lattices=grids,
            detector_paths=[{'path':o['path'],'method':o['detector'],'resize_scale_xy':o['resize_scale_xy']} for o in obs],
            boundary='Per-image contiguous unit lattice, no common physical-square origin; cannot use this for SL/LF extrinsics.')
        r=evaluate_2d_protocol(meta,obs,work);prior.append(r)
        print('KD_PARTIAL',p['directory'],p.get('source_suffix'),'selected',p['selected_count'],'valid',len(obs),
            [(q['variant'],q.get('full_fit_rms_px'),q.get('loo_fx_std_pct')) for q in r.get('results',[])],flush=True)
    dump(OUT/'2d_kd_summary.json',prior)
    export_csv(OUT/'2d_kd_summary.csv',[{'directory':r['directory'],'observer_protocol':r.get('observer_protocol','fixed_pattern'),
        'status':r['status'],'valid_frames':r['valid_frames'],'selected_count':r['selected_count'],
        'source_suffix':r.get('source_suffix'),'pattern_wh':r['pattern_wh'],'page_index0':r['page_index0'],
        **{k:v for k,v in q.items() if k not in ['folds','K','D']}}
        for r in prior for q in r.get('results',[{}])])


def finalize():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    updates=read_json(OUT/'root_reconciliation_updates.json')
    kd=read_json(OUT/'2d_kd_summary.json') if (OUT/'2d_kd_summary.json').exists() else []
    records={norm(r['root']):r for p in (OUT/'roots').glob('*.json') if (r:=read_json(p))}
    visual=read_json(OUT/'visual_target_examples.json') if (OUT/'visual_target_examples.json').exists() else []
    completed=[x for x in kd if x['status']=='complete']
    for row in updates:
        matches=[x for x in completed if under(x['directory'],row['root'])]
        for x in matches:
            group='unbound_2D_E34_'+tag(x['directory'])
            newrel={'experiment':'E34','work_group':group,
                'source_path_examples':[x['directory']],'relation':'fixed_directory_page_2D_KD_LOO_executed',
                'valid_frames':x['valid_frames'],'hardware_identity':'unbound','metric_board_pitch':'unknown'}
            if not any(q.get('experiment')=='E34' and q.get('work_group')==group for q in row['source_relations']):
                row['source_relations'].append(newrel)
            for key in ['work_group_suggestions','suggested_family_ids']:
                if group not in row[key]:row[key].append(group)
        row['representative_evidence']['source_relations']=row['source_relations']
        row['representative_evidence']['visual_review']=[v for v in visual if norm(v['root'])==norm(row['root'])]
        row['offline_questions_supported']=(['2D K/D image-domain fit and whole-frame stability; metric scale and hardware identity unbound.'] if matches else
            ['Source-path membership and existing experiment scope.'] if row['source_relations'] else
            ['Representative file/page/coordinate-domain inspection; detection negative only for sampled images.'])
    dump(OUT/'root_reconciliation_updates.json',updates);export_csv(OUT/'root_reconciliation_updates.csv',updates)
    unknown=[r for r in updates if r['was_unclassified']]
    counts=collections.Counter(r['current_category'] for r in unknown)
    unique_valid_sources={norm(p['path']) for x in completed for p in x['detector_paths']}
    selected_by_directory=collections.defaultdict(set)
    for x in kd:selected_by_directory[norm(x['directory'])].update(norm(p) for p in x['selected_before_detection'])
    s=read_json(OUT/'summary.json');s.update(kd_2D_completed_directories=len({norm(x['directory']) for x in completed}),
        kd_2D_completed_protocol_groups=len(completed),kd_2D_valid_frames=sum(x['valid_frames'] for x in completed),
        kd_2D_unique_valid_source_files=len(unique_valid_sources),
        kd_2D_attempted_directories=len({norm(x['directory']) for x in kd}),kd_2D_attempted_protocol_groups=len(kd),
        kd_2D_attempted_roots=len({norm(x['root']) for x in kd}),
        kd_2D_successful_roots=len({norm(x['root']) for x in completed}),
        kd_2D_unique_preselected_source_files=len(set().union(*selected_by_directory.values())) if selected_by_directory else 0,
        attempted_image_probes=sum(len(r.get('images',[])) for r in records.values()),
        metadata_probes=sum(len(r.get('metadata',[])) for r in records.values()),
        detector_timeout_images=sum(any(d.get('method')=='timed_out' for d in p.get('detection_attempts',[]))
             for r in records.values() for p in r.get('images',[])))
    dump(OUT/'summary.json',s)
    fig,axes=plt.subplots(1,2,figsize=(15,6),gridspec_kw={'width_ratios':[1.7,1]})
    items=counts.most_common();names=[k.replace('_',' ') for k,_ in items]
    axes[0].barh(np.arange(len(items)),[v for _,v in items],color='#5480a1');axes[0].set_yticks(np.arange(len(items)),names,fontsize=8)
    axes[0].invert_yaxis();axes[0].set_xlabel('Old unclassified roots (not independent hardware states)')
    axes[0].set_title(f'Actual bounded re-examination: n={len(unknown)}')
    for j,(_,v) in enumerate(items):axes[0].text(v+.15,j,str(v),va='center',fontsize=8)
    for j,x in enumerate(completed):
        label=norm(x['root'])[:1]+':'+Path(x['root']).name+'/'+Path(x['directory']).name
        for k,variant in enumerate(['pinhole','radial2']):
            q=next((q for q in x.get('results',[]) if q['variant']==variant and 'error' not in q),None)
            if q:axes[1].scatter(q['full_fit_rms_px'],q['loo_fx_std_pct'],label=label+' / '+variant,marker='o' if k else 's',s=40)
    axes[1].set(xlabel='Full-fit reprojection RMS (resized px)',ylabel='LOO fx standard deviation (%)',
                title='Low residual is not intrinsic identifiability')
    if completed:axes[1].set_yscale('log')
    if completed:axes[1].legend(fontsize=6,loc='best')
    axes[1].grid(alpha=.2);fig.tight_layout();fig.savefig(OUT/'root_coverage_kd.png',dpi=160);plt.close(fig)
    interesting=['1018','20250312','20250320','20250324','20250417','20250624','20251118','fat','all','20230906-scan','20231130','20240802psf']
    tiles=[]
    for name in interesting:
        r=next((r for r in records.values() if norm(r['root'])=='d:/bbnc/dataset/'+name.casefold()),None)
        if r:
            ims=[p for p in r.get('images',[]) if p.get('representative_png')]
            if ims:
                p=next((p for p in ims if p.get('checkerboard_detected')),ims[0])
                tiles.append((name,p))
    fig,axes=plt.subplots(3,4,figsize=(14,9))
    for ax in axes.ravel():ax.axis('off')
    for ax,(name,p) in zip(axes.ravel(),tiles):
        ax.imshow(Image.open(resolve_runtime_path(p['representative_png'])),cmap='gray')
        label=f"{name}: {p.get('pages',1)} page(s)"
        if p.get('checkerboard_detected'):label+=f" / checker {p['pattern_wh']}"
        ax.set_title(label,fontsize=9)
    fig.suptitle('Bounded representative images: page proxy only; no camera/board material identity inferred',fontsize=11)
    fig.tight_layout();fig.savefig(OUT/'representative_contact_sheet.png',dpi=150);plt.close(fig)
    validation={'old_root_count':len(updates),'unique_old_roots':len({norm(r['root']) for r in updates}),
        'old_unclassified_count':len(unknown),
        'all_204_required_merge_fields':all(all(k in r for k in ['root','classification','representative_evidence','remaining_gap','suggested_family_ids']) for r in updates),
        'max_representative_images_per_root':max([len(r.get('images',[])) for r in records.values()] or [0]),
        'no_root_absence_claim_from_negative_detection':all(not r['full_root_negative_board_claim'] for r in updates),
        'KD_files_in_own_fixed_directory':all(all(norm(Path(p).parent)==norm(x['directory']) for p in x['selected_before_detection']) for x in kd),
        'KD_max_unique_preselected_source_files_per_directory':max([len(v) for v in selected_by_directory.values()] or [0]),
        'KD_success_minimum8_valid_frames':all(x['valid_frames']>=8 for x in completed),
        'KD_LOO_train_n_minus1':all(len(f['train_sources'])==x['valid_frames']-1 and f['held_source'] not in f['train_sources']
             for x in completed for q in x['results'] if 'error' not in q for f in q['folds']),
        'KD_unit_grid_no_metric_depth':all(x['unit_grid_pitch'] and x['metric_scale']=='unknown_not_estimated' for x in completed),
        'initial_four_and_initial_insufficient_results_unchanged':read_json(OUT/'initial_four_unchanged_anchor.json')['initial_directory_results_preserved_exactly']
            if (OUT/'initial_four_unchanged_anchor.json').exists() else None,
        'pixel_reprojection_scope':'Resized fixed image domain, each held frame pose solved under training-only K/D; no absolute depth truth.',
        'source_data_production_remote_writes':False}
    assert validation['old_root_count']==validation['unique_old_roots']==204
    assert validation['max_representative_images_per_root']<=3
    assert validation['KD_max_unique_preselected_source_files_per_directory']<=24
    assert validation['all_204_required_merge_fields'] and validation['KD_files_in_own_fixed_directory'] and validation['KD_LOO_train_n_minus1']
    validation['status']='passed';dump(OUT/'validation.json',validation)
    print('FINAL',json.dumps(s,ensure_ascii=False),flush=True)


def repair_probes():
    dirs=[];assets=[]
    for sub in ['inventory','hdrive_inventory']:
        dirs+=read_json(INV/sub/'directories.json')
        assets+=read_json(INV/sub/'assets.json')+read_json(INV/sub/'evidence_files.json')
    for p in (OUT/'roots').glob('*.json'):
        rec=read_json(p)
        errors=[q for q in rec.get('images',[]) if 'func != 0 && cn <= 4' in q.get('error','')]
        if not errors:continue
        task={'root':rec['root'],'directories':[d for d in dirs if norm(d['root'])==norm(rec['root'])],
              'metadata_paths':[d['path'] for d in assets if norm(d.get('root',''))==norm(rec['root'])]}
        fresh=examine_root(task);fresh['initial_dtype_decode_errors_repaired']=errors;dump(p,fresh)
        print('REPAIRED',rec['root'],flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['probe','repair-probes','kd','expand-kd','partial-grid','finalize'],default='probe')
    p.add_argument('--workers',type=int,default=4);p.add_argument('--kd-limit',type=int,default=4)
    a=p.parse_args();cv2.setNumThreads(1)
    if a.phase=='probe':probe_main(a.workers)
    elif a.phase=='kd':kd_main(a.kd_limit)
    elif a.phase=='expand-kd':expand_kd()
    elif a.phase=='partial-grid':partial_grid_followup()
    elif a.phase=='repair-probes':repair_probes()
    else:finalize()


if __name__=='__main__':main()
