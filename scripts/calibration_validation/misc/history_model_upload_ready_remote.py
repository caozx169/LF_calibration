"""Validate one completed E30 dataset transfer before the GPU reads its files."""
import argparse
import json
import zipfile
from pathlib import Path


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--manifest',type=Path,required=True)
    args=ap.parse_args();manifest=json.loads(args.manifest.read_text())
    for e in manifest['entries']:
        p=args.root/e['input_npz'];assert p.stat().st_size==e['bytes'],(str(p),p.stat().st_size,e['bytes'])
        with zipfile.ZipFile(p) as z:
            keys=set(z.namelist());assert 'xy.npy' in keys
            assert 'views.npy' in keys or {'views_byteshuffled.npy','shape.npy','dtype.npy'}<=keys
    out=args.root/'_ready';out.mkdir(parents=True,exist_ok=True)
    (out/(manifest['dataset']+'.json')).write_text(json.dumps(dict(dataset=manifest['dataset'],n=len(manifest['entries']),bytes=sum(e['bytes'] for e in manifest['entries'])),indent=2))
    print('READY',manifest['dataset'],len(manifest['entries']),flush=True)


if __name__=='__main__':main()
