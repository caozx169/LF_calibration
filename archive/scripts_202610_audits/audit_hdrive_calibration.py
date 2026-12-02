"""Read-only supplementary inventory and old F: path candidates on H:.

Does not change dataset configs, assets, source timestamps or acquisition state.
Reuses the existing scanner and records file/header evidence, not pixel QA.
"""
from __future__ import annotations
import argparse
import collections
import datetime as dt
import json
from pathlib import Path
import re
import struct
import sys
import zipfile

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from audit_calibration_inventory import scan, dump, csvwrite, SKIP, ASSET, EVIDENCE


def bmp_header(path):
    try:
        with path.open('rb') as f: h=f.read(54)
        if len(h)<54 or h[:2]!=b'BM':return {'error':'missing BMP header'}
        w,hgt=struct.unpack_from('<ii',h,18)
        bpp=struct.unpack_from('<H',h,28)[0]
        compression=struct.unpack_from('<I',h,30)[0];offset=struct.unpack_from('<I',h,10)[0]
        minimum=offset+((abs(w)*bpp+31)//32)*4*abs(hgt)
        size=path.stat().st_size
        return {'width':w,'height':abs(hgt),'bpp':bpp,'compression':compression,'bytes':size,
                'minimum_uncompressed_bytes':minimum,'layout_complete':bool(compression==0 and size>=minimum),
                'limit':'header/length only; pixels not decoded'}
    except OSError as e:return {'error':str(e)}


def filename_date(name):
    match=re.search(r'(20\d{2})[-_]?(\d{2})[-_]?(\d{2})',name)
    if not match:return None
    try:return dt.date(*map(int,match.groups())).strftime('%Y%m%d')
    except ValueError:return None


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--drive',type=Path,default=Path('H:/'))
    ap.add_argument('--prior-inventory',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--reuse-scan',action='store_true',help='Refresh mappings/ZIP indices without repeating the directory/asset scan')
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    SKIP.update({'vitis0625','Xilinx','.Xil','.vscode'})
    entries=sorted(args.drive.iterdir())
    roots=[(p,'capture_or_dataset') for p in entries if p.is_dir() and re.fullmatch(r'20\d{6}(?:_\d+)?',p.name)]
    roots += [(args.drive/'项目验收','acceptance_export'),(args.drive/'task2'/'task2','hardware_processing_examples'),(args.drive/'tmp','unclassified_supplement')]
    selected={str(p) for p,k in roots}
    excluded=[{'path':str(p),'reason':'top-level discovery only; system, vendor tool, launcher or non-capture root; task2/task2 inspected separately'} for p in entries if str(p) not in selected]
    allroots=[];alldirs=[];assets=[];docs=[];archives=[];errors=[]
    if args.reuse_scan:
        oldscope=json.loads((args.output/'scope.json').read_text(encoding='utf8'))
        allroots=oldscope['roots'];errors=oldscope['errors'];roots=[]
        alldirs,assets,docs,archives=[json.loads((args.output/(n+'.json')).read_text(encoding='utf8')) for n in ['directories','assets','evidence_files','archives']]
    for root,kind in roots:
        print('SCAN',str(root),flush=True)
        rr,dd,aa,ee,zz,err=scan(root,kind)
        header_counts=collections.Counter();date_counts=collections.Counter()
        for d in dd:
            names=d.get('image_files',[])
            bmps=[n for n in names if n.lower().endswith('.bmp')]
            if bmps:
                p=Path(d['path'])/bmps[0];header=bmp_header(p)
                d['bmp_header_probe']={'path':str(p),**header}
                if 'error' not in header:header_counts[f"{header['height']}x{header['width']}x{header['bpp']}"]+=1
                else:errors.append({'path':str(p),'error':header['error']})
            dates=collections.Counter(x for x in map(filename_date,names) if x)
            if dates:d['image_filename_date_counts']=dict(dates);date_counts.update(dates)
        rr['bmp_probe_shapes_h_w_bpp_directory_counts']=dict(header_counts)
        rr['image_filename_date_counts']=dict(date_counts)
        allroots.append(rr);alldirs.extend(dd);assets.extend(aa);docs.extend(ee);archives.extend(zz);errors.extend(err)
        print('DONE',rr.get('files',0),'files',rr.get('assets',0),'assets',flush=True)
    # Acceptance ZIPs may have generic names rather than calibration keywords.
    archive_paths={x['path'] for x in archives}
    for d in alldirs:
        if not d.get('extensions',{}).get('.zip'):continue
        for path in sorted(Path(d['path']).glob('*.zip')):
            if str(path) in archive_paths:continue
            row={'path':str(path),'bytes':path.stat().st_size,'root':d['root']}
            try:
                with zipfile.ZipFile(path) as z:
                    names=z.namelist()
                    row.update(entries=len(names),calibration_candidates=[n for n in names if ASSET.search(n)],evidence_candidates=[n for n in names if EVIDENCE.search(n)],top_level_names=sorted({n.split('/')[0] for n in names}))
            except Exception as e:row['error']=str(e)
            archives.append(row);archive_paths.add(str(path))
    for r in allroots:r['archives']=sum(a.get('root')==r['root'] for a in archives)
    split_groups=collections.defaultdict(lambda:{'raw_dirs':[],'sl_dirs':[]})
    for d in alldirs:
        match=re.fullmatch(r'(20\d{2}\.\d{2}\.\d{2}-\d{6})_000([01])',Path(d['path']).name)
        if not match:continue
        g=split_groups[(d['root'],match.group(1))]
        if d['raw_bmp']:g['raw_dirs'].append({'path':d['path'],'bmp_count':d['raw_bmp']})
        if d['mpdat']:g['sl_dirs'].append({'path':d['path'],'mpdat_count':d['mpdat']})
    split_pairs=[]
    for (root,key),g in sorted(split_groups.items()):
        split_pairs.append({'root':root,'timestamp_key':key,**g,
                            'unique_raw_and_sl':len(g['raw_dirs'])==len(g['sl_dirs'])==1,
                            'same_parent':bool(len(g['raw_dirs'])==len(g['sl_dirs'])==1 and Path(g['raw_dirs'][0]['path']).parent==Path(g['sl_dirs'][0]['path']).parent),
                            'assessment':'matching directory timestamp only; physical synchronization and scan completeness not inferred'})
    prior=json.loads((args.prior_inventory/'scope.json').read_text(encoding='utf8'))
    old_dates={Path(r['root']).name for r in prior['roots'] if r['kind']=='capture_or_dataset'}
    new_dates=[r['root'] for r in allroots if r['kind']=='capture_or_dataset' and Path(r['root']).name not in old_dates]
    config=json.loads((args.prior_inventory/'configured_datasets.json').read_text(encoding='utf8'))
    mappings=[]
    for cfg in config:
        for s in cfg['sets']:
            for row in s['sample_rows']:
                oldpath=Path(row['raw_directory'])
                if oldpath.drive.lower()!='f:':continue
                candidate=args.drive.joinpath(*oldpath.parts[1:])
                names=sorted(candidate.iterdir()) if candidate.is_dir() else []
                bmps=[p for p in names if p.suffix.lower()=='.bmp']
                mp=[p for p in names if p.suffix.lower()=='.mpdat']
                header=bmp_header(bmps[0]) if bmps else None
                mappings.append({'dataset':cfg['config']['dataset_name'],'set':s['name'],'stem':row['stem'],
                                 'configured_raw':str(oldpath),'h_candidate':str(candidate),'exists':candidate.is_dir(),
                                 'bmp_count':len(bmps),'mpdat_count':len(mp),'bmp_first_header':header,
                                 'bmp_files':[str(p) for p in bmps],'mpdat_files':[str(p) for p in mp],
                                 'assessment':'same relative directory and sample key; content identity with original F source not proven; config unchanged'})
    cfg_summary=[]
    for name in dict.fromkeys(x['set'] for x in mappings):
        rows=[x for x in mappings if x['set']==name]
        cfg_summary.append({'set':name,'samples':len(rows),'h_directories_present':sum(x['exists'] for x in rows),
                            'with_bmp_and_mpdat':sum(bool(x['bmp_count'] and x['mpdat_count']) for x in rows),
                            'bmp_counts':dict(collections.Counter(x['bmp_count'] for x in rows)),
                            'mpdat_counts':dict(collections.Counter(x['mpdat_count'] for x in rows))})
    # Relative paths, sizes and names only for H/E raw copies, without reading pixels.
    candidate_parity=[]
    for root in allroots:
        hp=Path(root['root']);ep=Path(r'E:\rawdata')/hp.name
        if root['kind']!='capture_or_dataset' or not ep.is_dir():continue
        hfiles={};efiles={}
        for base,store in [(hp,hfiles),(ep,efiles)]:
            for pattern in ['*.bmp','*.mpdat']:
                for f in base.rglob(pattern):
                    if f.is_file():store[str(f.relative_to(base)).lower()]=f.stat().st_size
        shared=hfiles.keys()&efiles.keys()
        same=sum(hfiles[x]==efiles[x] for x in shared)
        candidate_parity.append({'batch':hp.name,'H_root':str(hp),'E_root':str(ep),'H_files':len(hfiles),'E_files':len(efiles),
                                 'common_relative_names':len(shared),'common_same_size':same,'common_different_size':len(shared)-same,
                                 'size_differences':[{'relative_path':x,'H_bytes':hfiles[x],'E_bytes':efiles[x],
                                                     'H_bmp_header':bmp_header(hp/x) if x.endswith('.bmp') else None,
                                                     'E_bmp_header':bmp_header(ep/x) if x.endswith('.bmp') else None} for x in sorted(shared) if hfiles[x]!=efiles[x]],
                                 'H_only_relative_paths':sorted(hfiles.keys()-efiles.keys()),'E_only_relative_paths':sorted(efiles.keys()-hfiles.keys()),
                                 'assessment':'name/size evidence only, not duplicate or binary parity proof'})
    for name,data in [('scope',{'date':dt.datetime.now().isoformat(),'roots':allroots,'excluded_roots':excluded,
                              'pruned_directory_names':sorted(SKIP),'errors':errors,'new_date_roots_vs_prior_scope':new_dates,
                              'count_semantics':'file copies/candidate directories; not independent acquisition counts or unique bytes'}),
                      ('directories',alldirs),('assets',assets),('evidence_files',docs),('archives',archives),
                      ('f_to_h_candidates',mappings),('f_to_h_summary',cfg_summary),('h_e_name_size_comparison',candidate_parity)]:dump(args.output/(name+'.json'),data)
    dump(args.output/'split_timestamp_pairs.json',split_pairs)
    csvwrite(args.output/'root_inventory.csv',allroots,['root','kind','files','assets','mpdat','bmp','avi','candidate_raw_pair_directories','bmp_probe_shapes_h_w_bpp_directory_counts','image_filename_date_counts'])
    csvwrite(args.output/'f_to_h_candidates.csv',mappings,['dataset','set','stem','configured_raw','h_candidate','exists','bmp_count','mpdat_count','bmp_first_header','assessment'])
    csvwrite(args.output/'directory_inventory.csv',alldirs,['root','path','role','files','raw_bmp','raw_avi','mpdat','local_raw_pair_evidence','prefield_candidates','postfield','z_proj','bmp_header_probe','image_filename_date_counts'])
    csvwrite(args.output/'asset_inventory.csv',assets,['path','root','name','bytes','shape','dtype','variables','inspection_error'])
    print(json.dumps({'roots':len(allroots),'files':sum(r.get('files',0) for r in allroots),'directories':len(alldirs),'assets':len(assets),'new_date_roots':new_dates,'f_to_h':cfg_summary,'errors':len(errors)},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
