"""Lossless transfer repack for E30, after the complete prepare manifest exists.

Float byte lanes are separated before zlib compression and reconstructed with
the ORIGINAL dtype. Every float stack is decoded and byte-compared before its
manifest entry is accepted. There is no floating-point arithmetic or rescaling.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path

import numpy as np

import scripts.calibration_validation.common.history_model_batch as M


def work(entry,source,out):
    target=out/entry['input_npz'];target.parent.mkdir(parents=True,exist_ok=True)
    original=source/entry['input_npz'];start=time.time()
    e=dict(entry,original_dtype=entry['dtype'],input_dtype=entry['dtype'],original_npz_bytes=original.stat().st_size)
    if not entry['dtype'].startswith('float') and not entry.get('anchor'):
        if not target.exists():
            try:os.link(original,target)
            except OSError:shutil.copyfile(original,target)
        e.update(storage_codec='npz_original',bytes=target.stat().st_size,byte_exact=True,seconds=time.time()-start)
        return e
    with np.load(original,allow_pickle=False) as a:
        views=np.ascontiguousarray(a['views']);xy=a['xy']
    shuffled=np.moveaxis(views.view(np.uint8).reshape(views.shape+(views.dtype.itemsize,)),-1,0).copy()
    temporary=target.with_name(target.stem+'.writing.npz')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for name,array in [('views_byteshuffled',shuffled),('shape',np.array(views.shape)),
                           ('dtype',np.array(views.dtype.str)),('xy',xy)]:
            with archive.open(name+'.npy','w',force_zip64=True) as stream:
                np.lib.format.write_array(stream,array,allow_pickle=False)
    del shuffled
    with np.load(temporary,allow_pickle=False) as a:
        decoded=np.moveaxis(a['views_byteshuffled'],0,-1).copy().view(np.dtype(str(a['dtype']))).reshape(tuple(a['shape']))
    assert np.array_equal(views.view(np.uint8),decoded.view(np.uint8)),(entry['dataset'],entry['key'])
    digest=hashlib.sha256(views.view(np.uint8)).hexdigest()
    temporary.replace(target)
    e.update(storage_codec='numpy_byteshuffle_zlib_v1',bytes=target.stat().st_size,byte_exact=True,
             decoded_views_sha256=digest,seconds=time.time()-start)
    return e


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=M.OUT)
    ap.add_argument('--workers',type=int,default=4);ap.add_argument('--expected-entries',type=int,default=434)
    args=ap.parse_args();source=args.root/'inputs';out=args.root/'transfer_inputs';out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    assert len(manifest['entries'])==args.expected_entries,('Complete manifest required',len(manifest['entries']))
    entries=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(work,e,source,out) for e in manifest['entries']]
        for i,f in enumerate(as_completed(futures),1):
            e=f.result();entries.append(e)
            if i%10==0:print('lossless repack',i,'/',len(futures),e['dataset'],e['bytes']/e['original_npz_bytes'],flush=True)
    by_key={(e['dataset'],e['key']):e for e in entries}
    entries=[by_key[(e['dataset'],e['key'])] for e in manifest['entries']]
    result=dict(manifest,entries=entries,storage='Float byte-lane shuffle+zlib level1, exact original dtype restoration before original model loader; integer NPZ unchanged')
    M.dump(out/'manifest.json',result)
    M.dump(args.root/'repack_summary.json',dict(n=len(entries),original_bytes=sum(e['original_npz_bytes'] for e in entries),
                                              transfer_bytes=sum(e['bytes'] for e in entries),all_byte_exact=all(e['byte_exact'] for e in entries)))
    print(json.dumps(json.loads((args.root/'repack_summary.json').read_text()),indent=2),flush=True)


if __name__=='__main__':main()
