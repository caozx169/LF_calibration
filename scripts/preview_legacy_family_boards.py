"""Render a few saved center images to identify historical acquisition families."""
from pathlib import Path
import argparse
import json
import cv2
import numpy as np
import tifffile
from PIL import Image, ImageDraw, ImageFont, ImageOps


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    cases=[
        ('20240511',Path(r'D:\BBNC\Dataset\20240511\LF\calibration\01\01_scan.tif'),None),
        ('20250317',Path(r'D:\BBNC\Dataset\20250317\checkboard\01.tif'),0),
        ('20250820',Path(r'D:\BBNC\Dataset\20250820\lf\checkboard\chosenviews\01.tif'),4),
        ('20251021',Path(r'D:\BBNC\Dataset\20251021\lf\checkboard\chosenviews\01.tif'),4),
    ]
    visible={
        '20240511':'Visual review: printed www.calib.io | 18x27 | Checker Size: 11 mm. Printed label is nominal, not independently measured physical spacing.',
        '20250317':'Visual review after correct float scaling: dense plain checker; no readable physical size label. Earlier simple uint8 clipping was unsuitable for board identification.',
        '20250820':'Visual review: checker with contrasting crosses, in front of USAF-1951 resolution patterns; not identified as the later plain 12x9 target.',
        '20251021':'Visual review: outdoor scene with people holding a large checker; physical spacing/lens still requires provenance.',
    }
    rows=[]
    sheet=Image.new('RGB',(1440,1120),'#eceff2')
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',26)
    for name,path,idx in cases:
        with tifffile.TiffFile(path) as tf:
            # The 64-page archive has no verified center mapping: page 0 is just a preview.
            page=0 if idx is None else idx
            a=tf.pages[page].asarray()
        vals=a[np.isfinite(a)];lo,hi=np.percentile(vals,[.2,99.8])
        b=np.uint8(np.clip((np.nan_to_num(a)-lo)/max(hi-lo,1e-8)*255,0,255))
        if max(b.shape)>1500:b=cv2.resize(b,None,fx=1500/max(b.shape),fy=1500/max(b.shape),interpolation=cv2.INTER_AREA)
        dest=args.output/f'{name}_historical_board.png';cv2.imwrite(str(dest),b)
        row={'dataset':name,'source':str(path),'page_zero_based':page,'selection_basis':'Single saved target image' if name=='20250317' else 'Page 5 of selected-view stack; no new ray-domain verification' if idx is not None else 'First page only; center mapping unknown','source_shape':list(a.shape),'display_percentiles_0p2_99p8':[float(lo),float(hi)],'output':str(dest),'visible_observation':visible[name],'note':'Display-only contrast/resizing; no physical size inference, fitting or source writes.'}
        rows.append(row);print(name,row['source_shape'],row['display_percentiles_0p2_99p8'],flush=True)
        n=len(rows)-1;x=(n%2)*720;y=(n//2)*560
        draw.text((x+16,y+10),name,fill='#20252b',font=font)
        thumb=ImageOps.contain(Image.open(dest).convert('RGB'),(688,504))
        sheet.paste(thumb,(x+16+(688-thumb.width)//2,y+48+(504-thumb.height)//2))
    (args.output/'legacy_board_previews.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
    sheet.save(args.output/'early_board_contact_sheet.jpg',quality=93)


if __name__=='__main__': main()
