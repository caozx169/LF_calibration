"""Bounded metadata-only outdoor-family audit. Does not decode image pixels."""
from pathlib import Path
import os,json,struct,datetime
import sys
import numpy as np
import tifffile
from scipy.io import loadmat,whosmat
sys.stdout.reconfigure(encoding='utf-8')

DATES=['20250505','20250702','20250916','20250917','20250918','20250923','20251021','20251024','20251029']
def header(p):
 try:
  if p.suffix.lower()=='.bmp':
   with p.open('rb') as f:h=f.read(54)
   if h[:2]!=b'BM':return {'error':'not BMP'}
   w,hh=struct.unpack('<ii',h[18:26]);return {'height':abs(hh),'width':w,'bit_depth':struct.unpack('<H',h[28:30])[0]}
  if p.suffix.lower() in ['.tif','.tiff']:
   with tifffile.TiffFile(p) as t:
    return {'pages':len(t.pages),'first_page_shape':t.pages[0].shape,'dtype':str(t.pages[0].dtype),'description':t.pages[0].description[:400]}
  if p.suffix.lower()=='.pcd':
   with p.open('rb') as f:
    lines=[]
    for _ in range(20):
     s=f.readline().decode('ascii',errors='replace').strip();lines.append(s)
     if s.startswith('DATA'):break
   return {'pcd_header':lines}
 except Exception as e:return {'error':str(e)}
 return None

def leaf_examples(root,limit=4):
 out=[]
 if not root.exists():return out
 for base,dirs,names in os.walk(root):
  dirs[:]=sorted(d for d in dirs if d not in ['__pycache__','.git'])
  bmp=sorted(n for n in names if n.lower().endswith('.bmp'))
  ref=sorted(n for n in names if Path(n).suffix.lower() in ['.mpdat','.pcd'])
  if bmp or ref:
   base=Path(base);picked=[]
   for n in (bmp[:1]+ref[:2]):
    p=base/n;picked.append({'path':str(p),'size_bytes':p.stat().st_size,'header':header(p)})
   out.append({'folder':str(base),'bmp_count_in_folder':len(bmp),'reference_count_in_folder':len(ref),'reference_extensions':sorted(set(Path(n).suffix for n in ref)),'examples':picked})
   if len(out)>=limit:break
 return out

h=[]
for date in DATES:
 p=Path('H:/')/date
 row={'date_directory':date,'path':str(p),'exists':p.exists(),'sampling':'bounded first4 RAW/reference folders, not complete counts','examples':leaf_examples(p)}
 if p.exists():row['top_level_entries']=[{'name':q.name,'directory':q.is_dir()} for q in sorted(p.iterdir())]
 h.append(row)

d=[]
for date in ['20250505','20250702','20250916_k','20251021','20251024','20251029']:
 p=Path('D:/BBNC/Dataset')/date
 row={'date_directory':date,'path':str(p),'tiff_examples':[],'mat_files':[]}
 for base,dirs,names in os.walk(p):
  dirs[:]=sorted(d for d in dirs if d not in ['__pycache__','.git'])
  tifs=sorted(n for n in names if n.lower().endswith('.tif') and not n.endswith('_z.tif') and not n.endswith('_n.tif'))
  if tifs and len(row['tiff_examples'])<15:
   q=Path(base)/tifs[0];row['tiff_examples'].append({'path':str(q),'header':header(q)})
  for n in names:
   if n.endswith('.mat'):
    q=Path(base)/n;info={'path':str(q),'bytes':q.stat().st_size}
    try:
     data=loadmat(q,simplify_cells=True)
     info['variables']=[{'name':k,'type':type(v).__name__,'shape':getattr(v,'shape',None)} for k,v in data.items() if not k.startswith('__')]
     info['mat_header']=data.get('__header__')
     if n=='coef.mat':info['small_values']={k:v for k,v in data.items() if not k.startswith('__') and (not isinstance(v,np.ndarray) or v.size<=20)}
     if n in ['camPose.mat','rect_calib.mat']:
      info['values']={k:v for k,v in data.items() if k in ['K','P','T','estimated_rotation','estimated_translation','centers_img','centers_lidar']}
      info['opaque_matlab_objects']=[k for k,v in data.items() if type(v).__name__=='MatlabOpaque']
     if n=='depths.mat' and 'depths' in data:
      vals=np.asarray(data['depths'],dtype=float).reshape(-1);info['depth_values_summary']={'count':len(vals),'min':float(np.nanmin(vals)),'max':float(np.nanmax(vals)),'units':'unlabelled in MAT; do not assume mm'}
    except Exception as e:info['read_error']=str(e)
    row['mat_files'].append(info)
 d.append(row)

source=[]
for file in ['main_lidar.m','prepare_dataset_foton.m','checkboard_intrin_calib.m','lidar_calib.m','pcd_transfrom.m','debug4.m','debug_board.m','script/extractwigner.m']:
 p=Path('D:/BBNC/LF_calibration')/file
 lines=p.read_text(encoding='utf8',errors='replace').splitlines()
 terms=['Nnum','scan_num','ftl','focal','pixelpitch','rootpath','rawdata_path','file_path','savepath','load(','pcread','loc(:,','imwrite','idxs','centeridx','uv_offsets','height =','width =']
 selected=[{'line':i+1,'text':s} for i,s in enumerate(lines) if any(t in s for t in terms)]
 source.append({'path':str(p),'lines':selected})

project=[]
for rel in ['项目验收/课题四/range_1021','项目验收/涛哥/range_1029']:
 p=Path('H:/')/rel
 examples=[]
 for b,ds,ns in os.walk(p/'data'):
  ds[:]=[x for x in sorted(ds) if x not in ['RAFT-Stereo','lightning_logs','checkpoints','results_replay_20260929','rehearsal_20260930']]
  fs=sorted(n for n in ns if n.endswith('.tif') and not n.endswith('_z.tif'))
  if fs:
   q=Path(b)/fs[0];examples.append({'path':str(q),'header':header(q)})
   if len(examples)>=3:break
 project.append({'path':str(p),'tiff_examples':examples})
out={'schema':'outdoor_family_evidence_v1','collected_at':datetime.datetime.now().isoformat(),'read_only':True,'scope':'Explicit H date roots and D counterparts; bounded raw header samples and light MAT metadata; no model, calibration, capture or whole-drive scan.','user_confirmed':['Outdoor mainly65MP physical13x13 LF family','Nikon70-200 zoom lens targeted200mm, may not exactly reach200mm','Two main LF chains65MP9x9 and65MP13x13 with different lenses'],'raw_samples':h,'d_dataset_metadata':d,'source_evidence':source,'acceptance_project_samples':project,'task2_boundary':'H:/task2/task2 top-level inspected scripts process FPGA/cache hex arrays; no camera/MLA/zoom calibration metadata established; do not infer physical13x13 from generated4D array dimensions.','tmp_boundary':'H:/tmp top-level empty at inspection.'}
ap=Path('D:/BBNC/Dataset/20250417/tmp/lf/calibration/camPose.mat')
if ap.exists():
 ad=loadmat(ap,simplify_cells=True)
 out['historical_K_source_check']={'path':str(ap),'K':ad.get('K'),'mat_header':ad.get('__header__'),'note':'lidar_calib.m explicitly loads this source; equality of saved K only proves numerical reuse, not constant optics or actual zoom.'}
out['family_interpretation']=[
 {'batches':['20250505','20250702','20251024'],'processed_angular_grid':'13x13 (169 TIFF pages)','processed_spatial_hw':[1611,2151],'scan_factor':'3x spatial relative to537x717; consistent with3x3 scan and9BMP sample groups, but dated source config not located','physical_chain':'13x13 processing evidence plus user family identification; exact lens/zoom/focus date unknown'},
 {'batches':['20251021','20251029'],'processed_angular_grid':'13x13 (169 TIFF pages)','processed_spatial_hw':[537,717],'scan_factor':1,'source_config':'main_lidar.m/prepare_dataset_foton.m explicit13,scan1;200mm nominal input','physical_chain':'65MP13x13 outdoor family supported; no exact zoom-ring telemetry'},
 {'batches':['20250916_k'],'processed_angular_grid':'9x9 (81 TIFF pages)','processed_spatial_hw':[2328,3111],'scan_factor':'consistent with3x3 scan','physical_chain':'do not merge with13x13 outdoor simply by nearby date; H0916 toD0916_k sample mapping not established'},
 {'batches':['H20250916','H20250917','H20250918','H20250923'],'raw':'65MP BMP,SL mpdat present in sampled group/sibling keys','physical_chain':'MLA and dated zoom unknown without source map; number9 BMPs is acquisition count, not angular grid dimension'}
]
def safe(x):
 if isinstance(x,np.ndarray):
  if x.size<100:return safe(x.tolist())
  return {'shape':x.shape,'dtype':str(x.dtype),'large_array_omitted':True}
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,bytes):return x.decode('utf8',errors='replace')
 if isinstance(x,dict):return {k:safe(v) for k,v in x.items() if not k.startswith('__')}
 if isinstance(x,(tuple,list)):return [safe(v) for v in x]
 if x is None or isinstance(x,(str,int,float,bool)):return x
 return repr(x)
print(json.dumps(safe(out),ensure_ascii=False,indent=2,allow_nan=False))
