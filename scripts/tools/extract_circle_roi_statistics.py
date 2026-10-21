"""Fixed image/target-derived ROI sensitivity; never use range to select pixels."""
from pathlib import Path
import argparse
import json
import numpy as np
import cv2


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--inputs',type=Path,required=True)
    ap.add_argument('--predictions',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    rows=json.loads((args.inputs/'results.json').read_text())['rows']
    rows=[r for r in rows if r['stride']==1 and r['mode']=='selected_step']
    yy,xx=np.indices((512,512)); output=[]
    for row in rows:
        p,rep=row['point'],row['repeat']; cx,cy,r=row['circle_crop_xy_radius']
        image=np.load(args.inputs/f'inputs/stride1/{p:02d}_{rep:02d}.npy')[4]
        disp=np.load(args.predictions/f'disparities/20261019_{p:02d}_{rep:02d}_white320.npy')
        radius=np.sqrt((xx-cx)**2+(yy-cy)**2)/r
        masks={f'disk{int(k*100):02d}': radius<k for k in [.4,.6,.8,.9,.95]}
        masks['ring40_80']=(radius>.4)&(radius<.8)
        masks['ring80_95']=(radius>.8)&(radius<.95)
        cross=(abs(xx-cx)<.12*r)|(abs(yy-cy)<.12*r)
        masks['cross80']=(radius<.8)&cross
        masks['quadrants80']=(radius<.8)&~cross
        bright=cv2.dilate((image>.98).astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)
        masks['disk80_no_saturation']=(radius<.8)&~bright
        # Black printed cross vs white disk, determined solely from intensities in this frame.
        disk_values=image[radius<.8]
        mid=.5*(np.percentile(disk_values,10)+np.percentile(disk_values,90))
        masks['dark80']=(radius<.8)&(image<mid)
        masks['light80']=(radius<.8)&(image>=mid)
        stats={}
        for name,mask in masks.items():
            values=disp[mask]; assert len(values)>50
            stats[name]=dict(n=int(len(values)),mean=float(values.mean()),median=float(np.median(values)),
                             trimmed_mean=float(np.mean(np.sort(values)[int(.1*len(values)):int(.9*len(values))])),
                             spatial_std=float(values.std()))
        output.append(dict(point=p,repeat=rep,Z_m=row['Z_m'],stats=stats))
    (args.out/'roi_statistics.json').write_text(json.dumps(dict(rows=output,definition='Fixed geometry/intensity ROIs, no depth-dependent pixel selection'),indent=2),encoding='utf-8')
    print('COMPLETE',len(output),list(stats),flush=True)


if __name__=='__main__': main()
