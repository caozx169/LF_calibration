"""Read saved White/MLA assets; export diagnostic figures, never calibrations.

All plotted locations are raw sensor coordinates. This does not estimate
mechanical MLA tilt or identify a physical camera from image dimensions.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import tifffile


def quantiles(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    return dict(zip(['p05', 'median', 'p95'], map(float, np.percentile(x, [5,50,95]))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    datasets = ['20260319', '20260524', '20260526', '20260526_2']
    locations = [('TL', .1, .1), ('TR', .1, .9), ('C', .5, .5), ('BL', .9, .1), ('BR', .9, .9)]
    fig, axes = plt.subplots(4, 7, figsize=(19, 11), constrained_layout=True)
    viewsfig, viewsaxes = plt.subplots(4, 5, figsize=(15, 10), constrained_layout=True)
    focusfig, focusaxes = plt.subplots(2, 3, figsize=(9, 6), constrained_layout=True)
    records = []
    offsets = [(0,0), (-3,-3), (-3,3), (3,-3), (3,3)]
    for row, dataset in enumerate(datasets):
        root = Path(r'D:\BBNC\Dataset') / dataset / 'raw_calib_assets'
        slope = tifffile.memmap(root / 'slope_map.tif', mode='r')
        ideal = np.load(root / 'mla_centers_ideal.npy')
        local = np.load(root / 'mla_centers_local.npy')
        delta = np.linalg.norm(local-ideal, axis=-1)
        iy, ix = ideal[:,:,0], ideal[:,:,1]
        col_yx = np.mean((ideal[:,-1]-ideal[:,0])/(ideal.shape[1]-1),axis=0)
        row_yx = np.mean((ideal[-1]-ideal[0])/(ideal.shape[0]-1),axis=0)
        record = {'dataset':dataset,'source':str(root),'raw_shape_h_w':list(slope.shape),
                  'grid_shape_h_w':list(ideal.shape[:2]),'column_step_yx':col_yx.tolist(),
                  'row_step_yx':row_yx.tolist(),
                  'inplane_column_angle_degrees':float(np.degrees(np.arctan2(col_yx[0],col_yx[1]))),
                  'local_minus_ideal_raw_pixel_norm':quantiles(delta), 'regions':{},
                  'limits':'Saved proxy-center deviations and White response; not physical optical-axis error or mechanical tilt; every position is raw sensor, not flipped output.'}
        thumbnail = cv2.resize(slope, (440,330), interpolation=cv2.INTER_AREA)
        vmax = float(np.nanpercentile(thumbnail,99))
        axes[row,0].imshow(thumbnail,cmap='gray',vmin=0,vmax=vmax)
        axes[row,0].set_title(f'{dataset}\nWhite area-averaged; p99={vmax:.2f}',fontsize=10)
        axes[row,1].imshow(cv2.resize(delta,(440,330),interpolation=cv2.INTER_AREA),cmap='magma',vmin=0,vmax=0.5)
        axes[row,1].set_title(f'|local - ideal|\np95={np.nanpercentile(delta,95):.3f} raw px',fontsize=10)
        for col,(name,fy,fx) in enumerate(locations,2):
            gr=int(round(fy*(ideal.shape[0]-1))); gc=int(round(fx*(ideal.shape[1]-1)))
            cy,cx=np.rint(ideal[gr,gc]).astype(int)
            patch=np.asarray(slope[cy-40:cy+41,cx-40:cx+41])
            axes[row,col].imshow(patch,cmap='gray',vmin=0,vmax=float(np.percentile(patch,99)))
            axes[row,col].set_title(f'{name}: raw ({cx},{cy})',fontsize=9)
            if dataset in ['20260524','20260526_2'] and name in ['C','TR','BL']:
                fa=focusaxes[['20260524','20260526_2'].index(dataset),['C','TR','BL'].index(name)]
                fa.imshow(patch,cmap='gray',vmin=0,vmax=float(np.percentile(patch,99)))
                fa.set_title(f'{dataset} {name}\nraw x={cx}, y={cy}',fontsize=10)
                fa.set_axis_off()
            region=delta[max(0,gr-25):gr+26,max(0,gc-25):gc+26]
            record['regions'][name]={'raw_xy':[int(cx),int(cy)],'local_ideal_residual':quantiles(region),
                                     'white_patch_p99':float(np.percentile(patch,99))}
        col_u=col_yx/np.linalg.norm(col_yx); row_u=row_yx/np.linalg.norm(row_yx)
        views=[]
        for dv,du in offsets:
            vy=iy+du*col_u[0]+dv*row_u[0]
            vx=ix+du*col_u[1]+dv*row_u[1]
            views.append(cv2.remap(slope,vx.astype(np.float32),vy.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE))
        scale=float(np.nanpercentile(views[0],99))
        for col,(v,(dv,du)) in enumerate(zip(views,offsets)):
            viewsaxes[row,col].imshow(v,cmap='gray',vmin=0,vmax=scale)
            viewsaxes[row,col].set_title(f'{dataset}  dv={dv}, du={du}',fontsize=10)
            viewsaxes[row,col].set_axis_off()
        record['view_rendering']={'normalization':'all five views in each row share center-view p99; no White correction, masks, crop, flip or field applied','center_p99':scale,'offsets_dv_du':offsets}
        for ax in axes[row]: ax.set_axis_off()
        records.append(record)
        print(dataset,record['local_minus_ideal_raw_pixel_norm'],flush=True)
        del slope, local, ideal, views
    fig.suptitle('Saved White / MLA evidence in raw sensor coordinates\nPupil patches independently normalized for shape; residual panels share 0–0.5 px scale',fontsize=14)
    viewsfig.suptitle('White sampled at ideal MLA centers and four angular offsets\nRaw sensor orientation; each row uses one common intensity scale; no correction',fontsize=14)
    fig.savefig(args.output/'mla_white_raw_panels.png',dpi=170)
    viewsfig.savefig(args.output/'mla_white_subviews.png',dpi=150)
    focusfig.suptitle('Pupil shape at center / top-right / bottom-left\nRaw sensor orientation; each patch independently normalized',fontsize=12)
    focusfig.savefig(args.output/'mla_corner_comparison.png',dpi=160)
    plt.close(fig);plt.close(viewsfig);plt.close(focusfig)
    (args.output/'mla_white_checks.json').write_text(json.dumps(records,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')


if __name__=='__main__': main()
