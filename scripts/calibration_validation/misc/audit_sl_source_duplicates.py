"""Exact decoded-gray and native-cache XYZ equality for explicit SL audit roots.

This compares observations, not hardware/focus families. No device/model use.
Hashes are only a fast candidate index; final duplicate requires numerical XYZ equality.
"""
import argparse,hashlib,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
import tifffile

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--inventory',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    d=json.loads(args.inventory.read_text(encoding='utf-8'))
    items={}
    for c in d['caches']:
        for p in c['sample_paths']:items[p]={'gray':p,'kind':'existing_cache','group':c['id']}
    for s in d['decode_candidates']:
        p=str(Path(s['output_dir'])/(s['key']+'.png'))
        if Path(p).exists():items[p]={'gray':p,'kind':'decoded_mpdat','group':s['group_id'],'source_mpdat':s['source_mpdat']}
    bygray=defaultdict(list);errors=[]
    for p,info in items.items():
        try:
            x=np.asarray(Image.open(p).convert('L'))
            bygray[(x.shape,hashlib.sha256(x.tobytes()).hexdigest())].append(info)
        except Exception as e:errors.append({'path':p,'error':str(e)})
    clusters=[];gray_only=[];compared=0
    for members in bygray.values():
        if len(members)<2:continue
        members.sort(key=lambda i:(i['kind']!='decoded_mpdat','depth_cache' not in i['gray'],i['gray']))
        pending=members[:]
        while pending:
            representative=pending.pop(0);prefix=Path(representative['gray']).with_suffix('')
            base=[tifffile.imread(str(prefix)+'_'+c+'.tif') for c in 'xyz'];matches=[representative];remain=[]
            for item in pending:
                q=Path(item['gray']).with_suffix('');summary=[];same=True;other=[]
                for c,a in zip('xyz',base):
                    v=tifffile.imread(str(q)+'_'+c+'.tif');exact=a.shape==v.shape and np.array_equal(a,v,equal_nan=True)
                    other.append(v)
                    summary.append({'component':c,'shape_equal':a.shape==v.shape,'exact_numeric_equal':bool(exact),'dtype_a':str(a.dtype),'dtype_b':str(v.dtype)})
                    same &= exact
                compared+=1
                if same:matches.append(item)
                else:
                    def valid(arr):
                        x,y,z=arr
                        return np.isfinite(x)&np.isfinite(y)&np.isfinite(z)&~((x==0)&(y==0)&((z==0)|(z==1500)))
                    shape_same=all(a.shape==v.shape for a,v in zip(base,other))
                    va=valid(base);vb=valid(other) if shape_same else None
                    valid_same=shape_same and np.array_equal(va,vb)
                    equivalent=valid_same and all(np.array_equal(a[va],v[va]) for a,v in zip(base,other))
                    gray_only.append({'a':representative['gray'],'b':item['gray'],'xyz':summary,
                                      'valid_mask_equal_after_documented_sentinel_rule':bool(valid_same),
                                      'exact_valid_XYZ_and_mask_equal':bool(equivalent),
                                      'valid_pixels_a':int(va.sum()),'valid_pixels_b':int(vb.sum()) if vb is not None else None})
                    remain.append(item)
            if len(matches)>1:clusters.append({'canonical':representative,'members':matches,'evidence':'decoded gray pixels exact equality AND all XYZ arrays exact numerical equality including NaN positions; independent physical capture identity is not inferred beyond identical retained observations'})
            pending=remain
    parent={p:p for p in items}
    def find(p):
        while parent[p]!=p:parent[p]=parent[parent[p]];p=parent[p]
        return p
    def join(a,b):parent[find(a)]=find(b)
    for cluster in clusters:
        for item in cluster['members'][1:]:join(cluster['canonical']['gray'],item['gray'])
    for pair in gray_only:
        if pair['exact_valid_XYZ_and_mask_equal']:join(pair['a'],pair['b'])
    merged=defaultdict(list)
    for p,item in items.items():merged[find(p)].append(item)
    equivalent_clusters=[]
    for members in merged.values():
        if len(members)<2:continue
        members.sort(key=lambda i:(i['kind']!='decoded_mpdat','depth_cache' not in i['gray'],i['gray']))
        equivalent_clusters.append({'canonical':members[0],'members':members,'evidence':'exact decoded gray plus either exact all XYZ or exact valid XYZ with equal masks under documented cache invalid sentinel rule; no tolerance/fit'})
    out={'method':'SHA256 of decoded grayscale pixels only indexes candidates; XYZ checked with numpy.array_equal(equal_nan=True), not tolerance or rigid alignment. A second tier normalizes only documented invalid NaN/all-zero/(0,0,1500) cache sentinels, then requires identical valid masks and exact valid XYZ.',
         'input_records':len(items),'gray_candidate_clusters':sum(len(v)>1 for v in bygray.values()),'xyz_pairs_compared':compared,
         'exact_observation_clusters':clusters,'redundant_record_count':sum(len(c['members'])-1 for c in clusters),
         'gray_equal_xyz_different':gray_only,'equivalent_observation_clusters':equivalent_clusters,
         'equivalent_redundant_record_count':sum(len(c['members'])-1 for c in equivalent_clusters),'errors':errors,
         'boundary':'Deduplication is for native SL observation aggregation only. Different LF preprocessing/parameter hypotheses must retain their own experiment records even when the SL reference is identical. No source deletion or production rewrite.'}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in out.items() if k not in ['exact_observation_clusters','gray_equal_xyz_different','equivalent_observation_clusters']},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
