"""Compare a few recovered H raw images to saved 1031 prefield center views.

Center-only replay of saved sampling/White geometry. No model, full LF pipeline,
fitting of calibrations, source writes or acquisition. A fitted display gain
checks image identity and does not validate radiometric calibration.
"""
from pathlib import Path
import argparse
import collections
import json
import cv2
import numpy as np
import tifffile
from PIL import Image,ImageDraw,ImageFont,ImageOps


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--inventory',type=Path,required=True)
    ap.add_argument('--prior-inventory',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    mapping=json.loads((args.inventory/'f_to_h_candidates.json').read_text(encoding='utf8'))
    configs=json.loads((args.prior_inventory/'configured_datasets.json').read_text(encoding='utf8'))
    cfg=next(x for x in configs if x['config']['dataset_name']=='20251031')
    bykey={(s['name'],r['stem']):r for s in cfg['sets'] for r in s['sample_rows']}
    optical=Path(cfg['config']['paths']['output_root'])/'raw_calib_assets'
    centers=np.load(optical/'mla_centers_ideal.npy')
    mx=np.ascontiguousarray(centers[::-1,:,1][:768,:1024]);my=np.ascontiguousarray(centers[::-1,:,0][:768,:1024])
    slope=tifffile.memmap(optical/'slope_map.tif',mode='r')
    ws=cv2.remap(slope,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    selected=[]
    for name in dict.fromkeys(x['set'] for x in mapping):
        group=[x for x in mapping if x['set']==name];selected.extend([group[0],group[len(group)//2]])
    sheet=Image.new('RGB',(1100,8*230),'white');draw=ImageDraw.Draw(sheet);font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    rows=[]
    for i,m in enumerate(selected):
        paths=sorted(map(Path,m['bmp_files']),key=lambda p:(p.stat().st_mtime,p.name))
        source=paths[0]
        raw=cv2.imread(str(source),cv2.IMREAD_GRAYSCALE)
        rv=cv2.remap(raw.astype(np.float32),mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        public=Path(bykey[(m['set'],m['stem'])]['public'])
        with tifffile.TiffFile(public) as tf:saved=tf.pages[40].asarray()
        corrected=rv/np.maximum(ws,1e-8)
        valid=np.isfinite(corrected)&(ws>0)&(rv<245)&(saved>8)&(saved<240)&(corrected>0)
        valid &= np.indices(valid.shape).sum(axis=0)%7==0
        x=corrected[valid];y=saved[valid].astype(float)
        gain=float(np.median(y/x));pred=np.clip(np.rint(corrected*gain),0,255)
        absdiff=np.abs(pred[valid]-y)
        corr=float(np.corrcoef(x,y)[0,1])
        r={'set':m['set'],'stem':m['stem'],'H_raw':str(source),'saved_prefield':str(public),'center_page_zero_based':40,
           'geometry':str(optical/'mla_centers_ideal.npy'),'white':str(optical/'slope_map.tif'),
           'sampled_valid_pixels':int(valid.sum()),'gain_fitted_for_identity_only':gain,
           'pearson_correlation':corr,'median_abs_difference_uint8':float(np.median(absdiff)),
           'p95_abs_difference_uint8':float(np.percentile(absdiff,95)),
           'limit':'Only 8 representative center images; brightness scale fitted; bad-pixel filling not replayed; no whole-folder binary parity or geometric accuracy claim.'}
        rows.append(r)
        for col,img in enumerate([pred.astype(np.uint8),saved]):
            thumb=ImageOps.contain(Image.fromarray(img).convert('RGB'),(520,194))
            sheet.paste(thumb,(col*550+(520-thumb.width)//2,i*230+28))
            draw.text((col*550+8,i*230+4),f"{m['set']}/{m['stem']} {'H raw center' if col==0 else 'saved prefield'}",font=font,fill='black')
        print(m['set'],m['stem'],corr,float(np.percentile(absdiff,95)),flush=True)
    (args.output/'source_identity_checks.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
    sheet.save(args.output/'source_identity_contact.jpg',quality=91)


if __name__=='__main__':main()
