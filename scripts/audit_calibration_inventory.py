"""Read-only discovery of local LF calibration data; outputs live separately.

No acquisition, fitting, correction, deletion or source rewrites. Counts describe
files/candidate sample directories, never deduplicated independent captures.
"""
from __future__ import annotations

import argparse
import ast
import collections
import csv
import datetime as dt
import json
import os
from pathlib import Path
import re
import zipfile
import math

import numpy as np
import tifffile
from scipy.io import loadmat, whosmat

REPO = Path(__file__).resolve().parents[1]
IMAGE = {'.bmp', '.tif', '.tiff', '.png', '.jpg', '.jpeg', '.avi'}
SKIP = {'.git', '__pycache__', '.pytest_cache', 'node_modules', 'site-packages',
        'third_party', 'vendor', 'envs', '.venv', 'runtime_src', 'checkpoints',
        'MARS_Camera_Mount', 'Rizon4_Checkerboard_Fixture'}
ASSET = re.compile(r'calib|campose|intrin|extrin|coef|field.?offset|centers?|slope|bias_map|fits_map|mask|white|remap|depthfromother|cameraparam', re.I)
EVIDENCE = re.compile(r'summary|report|status|comparison|compare|ablation|manifest|metric|result|readme|inventory|scope', re.I)
TARGET = re.compile(r'check|chess|board|white|calib|psf|bead|point|realign|gray|grey', re.I)
DATASET = re.compile(r'^(?:\d{4}|\d[._]|scan-data|Tor_|LF_ToF|white_compare|data|v2$|all$)', re.I)


def plain(x):
    if isinstance(x, Path): return str(x)
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    raise TypeError(type(x).__name__)


def dump(path, value):
    def clean(x):
        if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)): return [clean(v) for v in x]
        if isinstance(x, np.ndarray): return clean(x.tolist())
        if isinstance(x, np.generic): return clean(x.item())
        if isinstance(x, float) and not math.isfinite(x): return None
        if isinstance(x, Path): return str(x)
        return x
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def csvwrite(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False, default=plain) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def role(path):
    s = str(path).lower()
    if 'depth_cache' in s: return 'private_depth_cache'
    if any(v in s for v in ['white', 'raw_calib', 'slope']): return 'white_or_frontend'
    if any(v in s for v in ['check', 'chess']): return 'checkerboard_candidate'
    if 'pointboard' in s: return 'pointboard'
    if any(v in s for v in ['psf', 'bead']): return 'psf_or_point'
    if 'real' in s: return 'scene_or_realign'
    return 'unclassified'


def tif_header(path):
    try:
        with tifffile.TiffFile(path) as f:
            s = f.series[0]
            return {'path': str(path), 'shape': list(s.shape), 'dtype': str(s.dtype), 'pages': len(f.pages)}
    except Exception as e:
        return {'path': str(path), 'error': f'{type(e).__name__}: {e}'}


def inspect_asset(path):
    out = {'path': str(path), 'bytes': path.stat().st_size, 'mtime': path.stat().st_mtime, 'name': path.name}
    try:
        if path.suffix.lower() == '.mat':
            selected_keys = {'K', 'T', 'P', 'R_w2c', 't_w2c', 'a', 'b', 'c', 'fielda', 'fieldb', 'fieldc',
                             'uv_index_base', 'uv_order', 'offset_component_order', 'block_axis_order',
                             'uvs', 'uv_offsets', 'viewidxs', 'image_size', 'block_size',
                             'block_sample_count', 'block_fallback_mask', 'valid_files', 'depths_valid',
                             'impts2d_valid', 'intrinsic_source', 'intrinsic_source_mat', 'reproj_error'}
            try:
                info = whosmat(path)
            except TypeError as e:
                # scipy whosmat cannot list some MATLAB opaque class objects.
                # Explicit numeric variables remain readable without instantiating them.
                numeric = loadmat(path, variable_names=sorted(selected_keys))
                info = [(k, np.asarray(v).shape, str(np.asarray(v).dtype)) for k, v in numeric.items() if not k.startswith('__')]
                out['format_note'] = f'partial variable listing; MATLAB class/opaque metadata not decoded: {e}'
            except NotImplementedError:
                import h5py
                with h5py.File(path, 'r') as h:
                    out['variables'] = {k: {'hdf_storage_shape': list(v.shape) if isinstance(v, h5py.Dataset) else None, 'type': str(v.dtype) if isinstance(v, h5py.Dataset) else 'group'} for k, v in h.items() if not k.startswith('#')}
                    out['format'] = 'MATLAB v7.3; header/group metadata only'
                return out
            out['variables'] = {k: {'shape': list(sh) if sh is not None else None, 'type': ty} for k, sh, ty in info}
            keys = {k for k, sh, ty in info}
            requested = keys & selected_keys
            if requested and out['bytes'] < 64_000_000:
                m = loadmat(path, variable_names=list(requested))
                for key in requested - {'impts2d_valid', 'depths_valid', 'valid_files', 'reproj_error'}:
                    a = np.asarray(m[key])
                    if a.size <= 300: out[key] = a.tolist()
                if 'valid_files' in m:
                    flags = m['valid_files'].reshape(-1)
                    out['source_stack_count'] = len(flags)
                    out['valid_stack_count'] = int(np.count_nonzero(flags))
                if 'depths_valid' in m:
                    z = m['depths_valid'].reshape(-1)
                    z = z[np.isfinite(z) & (z > 0)]
                    out['depth_mm'] = {'positive_count': len(z), 'quantiles': np.percentile(z, [0, 5, 50, 95, 100]).tolist()} if len(z) else None
                if 'impts2d_valid' in m and 'uv_offsets' in m:
                    uv = np.asarray(m['uv_offsets'])
                    ci = np.flatnonzero(np.all(uv == 0, axis=1))
                    if len(ci) == 1:
                        xy = m['impts2d_valid'][:, :, ci[0]]
                        xy = xy[np.all(np.isfinite(xy), axis=1)]
                        size = np.asarray(m.get('image_size', [])).reshape(-1)
                        out['center_xy_min'] = xy.min(0).tolist()
                        out['center_xy_max'] = xy.max(0).tolist()
                        if len(size) == 2:
                            h, w = map(int, size)
                            hist, _, _ = np.histogram2d(xy[:, 1] - 1, xy[:, 0] - 1, bins=[np.linspace(0, h, 4), np.linspace(0, w, 5)])
                            out['corner_coverage_4x3_counts'] = hist.astype(int).tolist()
                            out['corner_coverage_occupied_cells'] = int(np.count_nonzero(hist))
                if 'reproj_error' in m:
                    e = m['reproj_error'].reshape(-1); e = e[np.isfinite(e)]
                    if len(e): out['stored_reprojection'] = {'n': len(e), 'mean': float(e.mean()), 'rmse': float(np.sqrt(np.mean(e ** 2))), 'p95': float(np.percentile(e, 95)), 'scope': 'stored historical residual, not recomputed'}
        elif path.suffix.lower() == '.npy':
            arr = np.load(path, mmap_mode='r', allow_pickle=False)
            out.update(shape=list(arr.shape), dtype=str(arr.dtype))
        elif path.suffix.lower() in {'.tif', '.tiff'}:
            out.update(tif_header(path))
    except Exception as e:
        out['inspection_error'] = f'{type(e).__name__}: {e}'
    return out


def scan(root, kind):
    dirs, assets, docs, archives, errors = [], [], [], [], []
    total, total_bytes = 0, 0
    def onerror(e): errors.append(str(e))
    if not root.exists(): return {'root': str(root), 'kind': kind, 'exists': False}, dirs, assets, docs, archives, errors
    for base, subdirs, names in os.walk(root, onerror=onerror, followlinks=False):
        subdirs[:] = sorted(n for n in subdirs if n not in SKIP and not Path(base, n).is_symlink())
        if kind == 'root_files_only': subdirs[:] = []
        p = Path(base)
        ext = collections.Counter()
        row = {'path': str(p), 'root': str(root), 'role': role(p), 'files': 0, 'bytes': 0, 'extensions': {},
               'mpdat': 0, 'raw_bmp': 0, 'raw_avi': 0, 'prefield_candidates': 0, 'postfield': 0, 'z_proj': 0}
        sample_files = []; public = {}; post = {}; depth = {}; samples = []
        for name in sorted(names):
            f = p / name
            try: st = f.stat()
            except OSError as e: errors.append(f'{f}: {e}'); continue
            suffix = f.suffix.lower()
            total += 1; total_bytes += st.st_size
            row['files'] += 1; row['bytes'] += st.st_size; ext[suffix] += 1
            if suffix in IMAGE: sample_files.append(name)
            if suffix == '.mpdat': row['mpdat'] += 1
            if suffix == '.bmp': row['raw_bmp'] += 1
            if suffix == '.avi': row['raw_avi'] += 1
            if suffix in {'.tif', '.tiff'}:
                if f.stem.endswith('_z_proj'): depth[f.stem[:-7]] = (f, st.st_mtime)
                elif f.stem.endswith('_interp'): post[f.stem[:-7]] = (f, st.st_mtime)
                elif re.fullmatch(r'\d+', f.stem): public[f.stem] = (f, st.st_mtime)
            isasset = suffix == '.mat' or (suffix in {'.npy', '.npz', '.tif', '.tiff', '.json', '.yaml', '.yml'} and ASSET.search(name))
            if isasset:
                item = inspect_asset(f) if suffix in {'.mat', '.npy', '.tif', '.tiff'} else {'path': str(f), 'bytes': st.st_size, 'mtime': st.st_mtime, 'name': name}
                item['root'] = str(root); assets.append(item)
            if suffix in {'.md', '.txt', '.json', '.csv', '.yaml', '.yml'} and EVIDENCE.search(name):
                docs.append({'path': str(f), 'root': str(root), 'bytes': st.st_size, 'mtime': st.st_mtime})
            if suffix == '.zip' and (TARGET.search(str(f)) or kind in {'research_repo', 'root_files_only'}):
                a = {'path': str(f), 'bytes': st.st_size}
                try:
                    with zipfile.ZipFile(f) as z:
                        entries = z.infolist()
                        a.update(entries=len(entries), calibration_candidates=[x.filename for x in entries if ASSET.search(x.filename)], evidence_candidates=[x.filename for x in entries if EVIDENCE.search(x.filename)])
                except Exception as e: a['error'] = str(e)
                archives.append(a)
        row['extensions'] = dict(ext)
        row.update(prefield_candidates=len(public), postfield=len(post), z_proj=len(depth))
        if public or post or depth:
            row.update(missing_z=sorted(set(public)-set(depth)), orphan_z=sorted(set(depth)-set(public)), missing_interp=sorted(set(public)-set(post)))
            row['z_older_than_public'] = [s for s in public.keys() & depth.keys() if depth[s][1] < public[s][1]]
            row['stack_probe'] = tif_header(next(iter(public.values()))[0]) if public else None
            row['depth_probe'] = tif_header(next(iter(depth.values()))[0]) if depth else None
            for stem in sorted(set(public) | set(post) | set(depth)):
                samples.append({'id': stem, 'public': str(public[stem][0]) if stem in public else None, 'interp': str(post[stem][0]) if stem in post else None, 'z_proj': str(depth[stem][0]) if stem in depth else None})
            row['samples'] = samples
        if row['mpdat'] or row['raw_bmp'] or row['raw_avi']:
            row['local_raw_pair_evidence'] = bool(row['mpdat'] and (row['raw_bmp'] or row['raw_avi']))
            row['image_files'] = sample_files
        if row['files']: dirs.append(row)
    result = {'root': str(root), 'kind': kind, 'exists': True, 'files': total, 'bytes': total_bytes, 'directories_with_files': len(dirs),
              'mpdat': sum(x['mpdat'] for x in dirs), 'bmp': sum(x['raw_bmp'] for x in dirs), 'avi': sum(x['raw_avi'] for x in dirs),
              'candidate_raw_pair_directories': sum(bool(x.get('local_raw_pair_evidence')) for x in dirs),
              'assets': len(assets), 'evidence_files': len(docs), 'archives': len(archives), 'read_errors': len(errors)}
    return result, dirs, assets, docs, archives, errors


def configurations():
    results = []
    for p in sorted((REPO / 'configs').glob('dataset_*.py')):
        cfg = None
        for node in ast.parse(p.read_text(encoding='utf-8-sig')).body:
            if isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id == 'CONFIG' for x in node.targets): cfg = ast.literal_eval(node.value)
        if cfg is None: continue
        rec = {'path': str(p), 'config': cfg, 'sets': []}
        paths = cfg['paths']
        cp = Path(paths['output_root']) / 'center_calib_assets' / 'iniCamPose.mat'
        cam_time = cp.stat().st_mtime if cp.exists() else None
        for key in ['checkerboard_sets', 'real_sets']:
            for s in paths.get(key, []):
                inp = Path(s['input_root']); out = Path(s.get('preprocess_dir', s.get('output_dir', '')))
                tifs = {x.stem: x for x in out.glob('*.tif') if re.fullmatch(r'\d+', x.stem)} if out.exists() else {}
                row = {'name': s['name'], 'kind': key, 'input': str(inp), 'output': str(out), 'input_exists': inp.exists(), 'output_exists': out.exists(), 'stacks': len(tifs), 'center_asset_exists': cp.exists(), 'missing_z': [], 'stale_z': [], 'missing_source_directory': [], 'missing_mpdat': [], 'sample_rows': []}
                for stem, f in sorted(tifs.items()):
                    z = f.with_name(stem + '_z_proj.tif'); it = f.with_name(stem + '_interp.tif'); rawdir = inp / stem
                    mp = list(rawdir.glob('*.mpdat')) if rawdir.exists() else []
                    pics = [v for v in rawdir.iterdir() if v.is_file() and v.suffix.lower() in {'.bmp', '.avi', '.tif', '.tiff'}] if rawdir.exists() else []
                    stale = z.exists() and (z.stat().st_mtime < f.stat().st_mtime or (cam_time is not None and z.stat().st_mtime < cam_time))
                    if not z.exists(): row['missing_z'].append(stem)
                    if stale: row['stale_z'].append(stem)
                    if not rawdir.exists(): row['missing_source_directory'].append(stem)
                    elif not mp: row['missing_mpdat'].append(stem)
                    row['sample_rows'].append({'stem': stem, 'public': str(f), 'z_exists': z.exists(), 'interp_exists': it.exists(), 'z_stale_timestamp': bool(stale), 'raw_directory': str(rawdir), 'raw_directory_exists': rawdir.exists(), 'mpdat_files': [str(v) for v in mp], 'raw_image_files': [str(v) for v in pics]})
                rec['sets'].append(row)
        results.append(rec)
    return results


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--refresh-inspection-errors', action='store_true')
    ap.add_argument('--extend-scope', action='store_true', help='Add newly discovered roots and refresh configured mapping without rescanning existing roots')
    args = ap.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    if args.refresh_inspection_errors:
        path = args.output / 'assets.json'
        assets = json.loads(path.read_text(encoding='utf-8'))
        for i, item in enumerate(assets):
            if 'inspection_error' in item:
                assets[i] = {**inspect_asset(Path(item['path'])), 'root': item['root']}
        dump(path, assets)
        csvwrite(args.output / 'asset_inventory.csv', assets, ['path','root','name','bytes','mtime','shape','dtype','source_stack_count','valid_stack_count','depth_mm','corner_coverage_occupied_cells','inspection_error'])
        print(json.dumps({'remaining_inspection_errors': sum('inspection_error' in x for x in assets)}))
        return
    roots = []; excluded = []
    supplements = {'14_13_36', '15_11_59', '20_24_13', '22_33_58', '22_38_12', 'fat', 'tmp', 'scene 10', 'sLF_range', 'f6_226_wigner'}
    for base in [Path(r'D:\BBNC\Dataset'), Path(r'E:\rawdata')]:
        for p in sorted(base.iterdir()):
            if not p.is_dir(): continue
            if base.name == 'rawdata' or DATASET.search(p.name) or p.name in supplements or p.name.startswith('2'): roots.append((p, 'capture_or_dataset'))
            else: excluded.append({'path': str(p), 'reason': 'outside dated/legacy capture naming; top-level discovery only; synthetic/downloaded or unclassified'})
    for p in [REPO, Path(r'D:\BBNC\LF_calibration'), Path(r'D:\LFdisp_0916_staging'), Path(r'D:\BBNC\LFdisp'), Path(r'D:\BBNC\LF_disp_demo'), Path(r'D:\BBNC\LFattNet_demo'), Path(r'E:\LFdisp_infer'), Path(r'D:\tmp\lfdisp_repro_20260924')]:
        roots.append((p, 'research_repo' if p in [REPO, Path(r'D:\BBNC\LF_calibration')] else 'deployment_or_experiment_copy'))
    for p in [Path(r'D:\BBNC\Dataset'), Path(r'E:\rawdata')]: roots.append((p, 'root_files_only'))
    for p in [Path(r'D:\BBNC\REALIGN'), Path(r'D:\BBNC\MATLAB code'), Path(r'D:\BBNC\Lens_correction_demo_code'), Path(r'D:\BBNC\PSF_NO_SCAN')]: roots.append((p, 'adjacent_optical_tools'))
    allroots, alldirs, allassets, alldocs, allarchives, allerrors = [], [], [], [], [], []
    if args.extend_scope:
        old = json.loads((args.output / 'scope.json').read_text(encoding='utf-8'))
        allroots, allerrors = old['roots'], old['errors']
        alldirs, allassets, alldocs, allarchives = [json.loads((args.output / n).read_text(encoding='utf-8')) for n in ['directories.json','assets.json','evidence_files.json','archives.json']]
        existing = {r['root'] for r in allroots}
        roots = [(p, k) for p, k in roots if str(p) not in existing]
    for root, kind in roots:
        print(f'SCAN {root}', flush=True)
        r, ds, ass, docs, zips, errs = scan(root, kind)
        allroots.append(r); alldirs.extend(ds); allassets.extend(ass); alldocs.extend(docs); allarchives.extend(zips); allerrors.extend(errs)
        print(f'DONE files={r.get("files",0)} assets={len(ass)} errors={len(errs)}', flush=True)
    cfgs = configurations()
    dump(args.output / 'scope.json', {'date': dt.datetime.now().isoformat(), 'roots': allroots, 'excluded_roots': excluded, 'pruned_directory_names': sorted(SKIP), 'errors': allerrors, 'count_semantics': 'file copies and candidate directories, not globally unique independent captures'})
    dump(args.output / 'directories.json', alldirs)
    dump(args.output / 'assets.json', allassets)
    dump(args.output / 'evidence_files.json', alldocs)
    dump(args.output / 'archives.json', allarchives)
    dump(args.output / 'configured_datasets.json', cfgs)
    csvwrite(args.output / 'root_inventory.csv', allroots, list(allroots[0]))
    csvwrite(args.output / 'directory_inventory.csv', alldirs, ['root','path','role','files','bytes','extensions','raw_bmp','raw_avi','mpdat','local_raw_pair_evidence','prefield_candidates','postfield','z_proj','missing_z','orphan_z','z_older_than_public'])
    csvwrite(args.output / 'asset_inventory.csv', allassets, ['path','root','name','bytes','mtime','shape','dtype','source_stack_count','valid_stack_count','depth_mm','corner_coverage_occupied_cells','inspection_error'])
    rows = [{**{k: v for k, v in sample.items()}, 'dataset': c['config']['dataset_name'], 'set': s['name']} for c in cfgs for s in c['sets'] for sample in s['sample_rows']]
    csvwrite(args.output / 'configured_samples.csv', rows, ['dataset','set','stem','public','z_exists','interp_exists','z_stale_timestamp','raw_directory','raw_directory_exists','mpdat_files','raw_image_files'])
    print(json.dumps({'roots': len(allroots), 'dirs': len(alldirs), 'assets': len(allassets), 'evidence_files': len(alldocs), 'archives': len(allarchives), 'configured_samples': len(rows), 'errors': len(allerrors)}), flush=True)


if __name__ == '__main__': main()
