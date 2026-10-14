"""Read existing ledgers plus bounded directory metadata; writes isolated inventory only."""

from configs.contracts import RUNS_ROOT, resolve_runtime_path
import csv
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(r'D:\BBNC\LF_calibration_v2')
_ap=argparse.ArgumentParser(description=__doc__);_ap.add_argument('--output-root',type=Path,default=RUNS_ROOT / 'calibration/20260930_all_sl');_ap.add_argument('--audit-root',type=Path,default=ROOT/'docs/calibration/audits/20260925');_args=_ap.parse_args()
BASE=_args.output_root
AUDIT=_args.audit_root

def readj(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def isboard(s):
    s=s.lower()
    return any(x in s for x in ['check','chess','board','charu','calib','bdb']) and not any(x in s for x in ['pointboard','white','dot','ball'])

rows=[]
for rel in ['inventory/directory_inventory.csv','hdrive_inventory/directory_inventory.csv']:
    with (AUDIT/rel).open(encoding='utf-8-sig',newline='') as f:
        for line,r in enumerate(csv.DictReader(f),2):
            r['ledger']=str(AUDIT/rel);r['ledger_line']=line;rows.append(r)

# Search only directories already listed in the ledger; also include inline caches.
caches=[]
for r in rows:
    if not r['root'].startswith('D:\\BBNC\\Dataset\\'):continue
    ext=r.get('extensions','')
    if '.png' not in ext or '.tif' not in ext:continue
    p=Path(r['path'])
    gray=sorted(x for x in p.glob('*.png') if all(x.with_name(x.stem+'_'+c+'.tif').exists() for c in 'xyz'))
    if not gray:continue
    caches.append({'id':str(p),'dataset':Path(r['root']).name,'path':str(p),'set':p.name,
                   'count':len(gray),'stems':[x.stem for x in gray],
                   'checkerboard_candidate':isboard(str(p.relative_to(Path(r['root'])))),
                   'coordinate_status':'Existing SL cache: native pixel grid; per-generation XYZ/SDK transform must be read from original producer, not inferred solely from filename.',
                   'gray_xyz_complete':True,'sample_paths':[str(x) for x in gray],
                   'ledger':r['ledger'],'ledger_line':r['ledger_line']})

raw=defaultdict(list)
for r in rows:
    if not int(r.get('mpdat') or 0):continue
    if r['root'].startswith(str(ROOT)):continue # copies only, listed separately below
    root=Path(r['root']);p=Path(r['path']);parts=p.relative_to(root).parts
    group=parts[0] if len(parts)>1 else '(root)' if not parts else parts[0]
    if root.name in ['20250918','20250923']:group='timestamp_groups'
    raw[(str(root),group)].append(r)

split=readj(AUDIT/'hdrive_inventory/split_timestamp_pairs.json')
pairmap={s['path']:q['raw_dirs'] for q in split for s in q['sl_dirs']}
aliases={'checkboard':['checkboard','checkerboard','checker_remap','checkboard_remap'],
         'checkboard2':['checkboard2','checkerboard2','checker2_remap','checkboard2_remap'],
         'checker':['checker','checkerboard','checker_remap'],
         'checker2':['checker2','checkerboard2','checker2_remap']}
groups=[]
for (rootstr,group),rs in sorted(raw.items()):
    root=Path(rootstr);date=root.name
    candidate=isboard(group)
    if rootstr.startswith('H:') and date in ['20250916','20250918','20250923']:candidate=True
    kind='checkerboard_candidate_by_name' if candidate else 'SL_scene_kind_unclassified_or_nonchecker_by_name'
    drive=root.drive.rstrip(':')
    id=f'{drive}_{date}__{group}'.replace('(root)','root')
    cs=[c for c in caches if c['dataset']==date and c['set'] in aliases.get(group,[group])]
    # Existing H->E copies route to the E canonical working root; name/size evidence only.
    dup=None
    if drive=='H' and date in ['20250802','20250901','20250903']:
        dup=f'E_{date}__{group}'
    if drive=='H' and date=='20250819' and group in ['board','board2','checkboard']:
        dup=f'E_20250820__{group}'
    if drive=='E' and date=='20251031':dup=f'H_20251031__{group}'
    samples=[]
    if candidate or date in ['20240925','20241008']:
        for rr in rs:
            p=Path(rr['path'])
            if not p.exists():continue
            files=list(p.iterdir())
            lf=[str(x) for x in files if x.suffix.lower() in ['.bmp','.avi']]
            for mp in sorted(x for x in files if x.suffix.lower()=='.mpdat'):
                stem=mp.stem if p==root else p.name
                cc=[c for c in cs if stem in c['stems']]
                samples.append({'key':stem,'source_mpdat':str(mp),'mpdat_bytes':mp.stat().st_size,
                    'source_directory':str(p),'lf_raw_files_same_directory':lf,
                    'lf_timestamp_partner':pairmap.get(str(p)),
                    'existing_cache_candidates':[{'gray':str(Path(c['path'])/(stem+'.png')),'cache_id':c['id']} for c in cc],
                    'pairing_status':'same raw directory' if lf else 'matching directory timestamp' if str(p) in pairmap else 'LF counterpart not located in this source directory',
                    'cache_match_boundary':'same dataset/set/stem only; original cache-to-MPDAT content mapping not independently proven here'})
    groups.append({'id':id,'root':rootstr,'dataset_folder':date,'set':group,'scope_class':kind,
        'mpdat_count_from_ledger':sum(int(x['mpdat']) for x in rs),'source_directory_count':len(rs),
        'sample_metadata_rechecked':len(samples),'samples':samples,'existing_cache_group_ids':[c['id'] for c in cs],
        'possible_duplicate_of':dup,'duplicate_boundary':'name/size/layout/source mapping; no content equality claim or independent-pose count',
        'nominal_board_mm':{'20250820':15,'20250903':20,'20251222':25,'20260319':20,'20260524':20,'20260526':25,'20260526_2':25,'20260604':25}.get(date),
        'board_source':'current family/config/saved WorldPoints nominal only; unknown remains null; no physical certificate',
        'next':'use existing gray+XYZ; decode only missing source samples' if cs else 'decode MPDAT to isolated cache; check actual board pattern/spacing before any LF pose solve' if candidate else 'retain in scope ledger; target kind not established as chessboard, inspect representative before including or excluding',
        'ledger_sources':sorted({x['ledger'] for x in rs}),'source_directories':[x['path'] for x in rs]})

decode=[]
for g in groups:
    if g['possible_duplicate_of']:continue
    if g['scope_class']!='checkerboard_candidate_by_name':continue
    for s in g['samples']:
        if not s['existing_cache_candidates']:
            decode.append({'group_id':g['id'],'dataset':g['dataset_folder'],'set':g['set'],**s,
                'output_dir':str(BASE/'decoded_cache'/g['id']/'checkerboard')})

out={'schema':'all-SL-source-inventory/v1','date':'2026-09-30','scope':'All retained local SL cache groups and MPDAT groups in prior D/E/H ledgers plus explicitly audited P16; LiDAR/pure LF excluded. A candidate folder is not a confirmed checkerboard image.',
 'count_boundary':'Counts are files/groups, not unique poses. Duplicate roots, derivative copies and ambiguous source maps remain explicit.',
 'caches':caches,'raw_groups':groups,'decode_candidates':decode,
 'known_copy_relations':readj(AUDIT/'hdrive_inventory/h_e_name_size_comparison.json'),
 'F_to_H_source_map':str(AUDIT/'hdrive_inventory/f_to_h_candidates.json'),
 'split_timestamp_pair_map':str(AUDIT/'hdrive_inventory/split_timestamp_pairs.json'),
 'P16':{'recent':{'source':'P16Gen2:D:/LFdisp_repro_20260924/pairs/20260924_230215','scene_count':1,'LF_frames':2,'SL_frames':1,'local_copy':str(BASE/'p16_20260924_230215'),'cache':str(BASE/'decoded_cache/P16_20260924/checkerboard'),'board':'ChArUco12x9 squares15mm; second ordinary board physical spacing unknown','pairing':'static sequential before/after; not independent poses or hard synchronization','manifest':str(BASE/'decoded_cache/P16_20260924/checkerboard/manifest.json')},
 'old0806':{'source':'P16Gen2:D:/LFdisp_PA_0806','LF_only_calib':'28 CharuCo15mm +56 checker20mm +27white; excluded from native SL chessboard without paired SL','accuracy':'40 LF raw plus SL structured_depth/texture; no native XYZ/K confirmed, cannot manufacture XYZ or calibrate full SE3 from scalar depth alone','ball':'6SL-only plus2SL gray/XYZ ball_pair; not LF paired checkerboard; first ball_pair gray explicitly invalid','evidence':str(AUDIT/'evidence/p16_inventory.json')}},
 'not_included_as_SL':{'LiDAR':'PCD/neuvsnap outdoor0505/0702/1021/1024/1029; separately covered by prior matrix, not this SL task','Ubuntu_LF_only':'21LF sessions have no MPDAT in audited trees; external pairing unknown, not added as SL','ToF':'LF_ToF_paired_data_01/02 is different reference modality, excluded'},
 'remaining_limits':['Unclassified SL scene names (real/continue/test/hua/MTF etc) remain listed, not silently declared nonboard; no exhaustive visual classification of all such scenes yet.',
 'H20250509 actual capture filenames include August; top directory date cannot be acquisition identity.',
 'H20250819 vs E20250820 source alias needs bounded name/size comparison; excluded duplicate decode temporarily, not a binary-equivalence conclusion.',
 'Some existing cache stems have more/less samples than raw sets; difference not removed silently.',
 'No independent precision certification requested or inferred; target is nominal spacing/relative performance comparison.']}
BASE.mkdir(parents=True,exist_ok=True)
closure=BASE/'source_closure.json'
if closure.exists():out['scope_closure']=readj(closure)
for sample in out['decode_candidates']:
    cp=resolve_runtime_path(sample['output_dir']);key=sample['key']
    sample['decode_state']='decoded_complete' if (cp/(key+'_source.json')).exists() and (cp/(key+'.png')).exists() and all((cp/(key+'_'+c+'.tif')).exists() for c in 'xyz') else 'not_decoded'
(BASE/'source_inventory.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
md=['# 全SL棋盘来源盘点','', '2026-09-30。只读既有D/E/H总账及指定目录metadata，新增解码只写本tmp。现有缓存既可能在depth_cache，也可能嵌在checker_remap/checker等目录，不能按目录名判缺失。','',
 '完整逐样本源路径、候选LF配对、缓存和待解码列表见[source_inventory.json](source_inventory.json)。数量是文件/工作组，不是独立姿态或精度通过数；H/E副本不累计为新实验。','',
 '## 现存灰度+XYZ缓存','', '| 日期工作组 | 缓存目录 | 完整套数 | 是否棋盘候选 |','|---|---|---:|---|']
for c in caches:md.append(f"| {c['dataset']} | {c['path']} | {c['count']} | {'是（按目录语义，检测另记）' if c['checkerboard_candidate'] else '未定/其他场景，不能自动当棋盘'} |")
md+=['','## MPDAT源与遗漏支线','','| 源组 | MPDAT数 | 缓存候选 | 副本/范围 | 下一项 |','|---|---:|---|---|---|']
for g in groups:
 md.append(f"| {g['id']} | {g['mpdat_count_from_ledger']} | {'; '.join(g['existing_cache_group_ids']) or '未定位同set缓存'} | {g['possible_duplicate_of'] or g['scope_class']} | {g['next']} |")
md+=['','## P16与不可做边界','',
 '- P16 0924：已只读复制1个场景的SL7通道NPY、gray/texture、capture metadata、LF中心before/after及K；本地路径p16_20260924_230215。标准cache在decoded_cache/P16_20260924/checkerboard，X/Y保持native，Z=1500-Znative，invalid status/非finite置NaN。原NPY未改。ChArUco15mm明确，普通板格距未知。可以做SL内格距与单场景候选T，不能叫独立多姿态外参。',
 '- P16 0806：111张标定raw为LF-only；40accuracy组有LF+SL Z/texture，但没确认完整XYZ和SL K，无法无依据生成native XYZ或完整外参。6球和2ball_pair是SL-only，不是本次棋盘集。',
 '- Ubuntu LF-only、LiDAR PC​​D、ToF不混入本次SL集合。',
 '- E/H raw有real/continue/test/hua/MTF等未定场景，全部在JSON保留；目录名称不是视觉确认，不能以本次已识别棋盘组宣称这些从未拍过板。',
 '- H20250509内含8月采集、H20250819与E0820疑同源；只有名字/大小/来源映射证据，不宣称逐字节一致。',
 '',f"当前索引：{len(caches)}个完整灰度XYZ目录，{len(groups)}个原始MPDAT组，{len(decode)}个未找到同set/stem缓存且未被选作副本的棋盘候选；当前解码状态逐项保留在JSON。检测结果和新解码manifest应追加关联，不重复统计旧cache。",'']
(BASE/'source_inventory.md').write_text('\n'.join(md),encoding='utf-8')
print(json.dumps({'caches':len(caches),'raw_groups':len(groups),'decode_candidates':len(decode),
 'decode_groups':dict(Counter(x['group_id'] for x in decode))},ensure_ascii=False),flush=True)
