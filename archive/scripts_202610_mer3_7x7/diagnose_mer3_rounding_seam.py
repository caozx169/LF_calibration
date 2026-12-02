"""Isolate rounded-center phase seams and test CFA-aware angular resampling."""
from pathlib import Path
import json

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.tools.decode_mer3_subaperture import decode_native_view, display_rgb


def subpixel_views(raw, centers):
    rows, cols = centers.shape[:2]
    yy, xx = np.indices((rows, cols))
    anchor = np.rint(centers[0, 0]).astype(int)
    base_y, base_x = anchor[0]+7*yy, anchor[1]+7*xx
    shift_y, shift_x = centers[..., 0]-base_y, centers[..., 1]-base_x
    lower_y, lower_x = np.floor(shift_y).astype(int), np.floor(shift_x).astype(int)
    weight_y, weight_x = (shift_y-lower_y).astype(np.float32), (shift_x-lower_x).astype(np.float32)
    cache = {}
    results, validities = [], []
    bcol = np.median(np.diff(centers.astype(float), axis=1), axis=(0, 1))[::-1]
    brow = np.median(np.diff(centers.astype(float), axis=0), axis=(0, 1))[::-1]
    inverse = np.linalg.inv(np.stack([bcol, brow], axis=1))

    def plane(v, u):
        key = (v, u)
        if key not in cache:
            sy, sx = base_y+v, base_x+u
            if sy.min()<0 or sx.min()<0 or sy.max()>=raw.shape[0] or sx.max()>=raw.shape[1]:
                raise ValueError("Anchor angular sampling exceeds sensor")
            relative = np.stack([sx-centers[...,1],sy-centers[...,0]],-1)@inverse.T
            parent = np.max(np.abs(relative),axis=-1)<=.5
            if parent.all():
                rgb, valid, _ = decode_native_view(raw, sy, sx)
            else:
                # Mask cell ownership before CFA completion, so a colour
                # estimate cannot borrow an out-of-cell neighbour first.
                value=raw[sy,sx].astype(np.float32)
                red=(sy%2==0)&(sx%2==0)
                blue=(sy%2==1)&(sx%2==1)
                rgb=np.zeros((*value.shape,3),np.float32)
                valid=np.ones(value.shape,bool)
                for channel,colour in enumerate((red,~(red|blue),blue)):
                    measured=colour&parent
                    taps=np.array([1,2,1] if channel==1 else [1,2,3,2,1],np.float32)
                    kernel=np.outer(taps,taps)
                    weight=cv2.filter2D(measured.astype(np.float32),-1,kernel)
                    numerator=cv2.filter2D(np.where(measured,value,0),-1,kernel)
                    np.divide(numerator,weight,out=rgb[...,channel],where=weight>0)
                    rgb[...,channel][measured]=value[measured]
                    valid &= weight>0
            cache[key] = rgb,valid
        return cache[key]

    for dv in range(-3, 4):
        for du in range(-3, 4):
            view = np.zeros((rows, cols, 3), np.float32)
            valid = np.ones((rows, cols), bool)
            for oy, wy in ((0, 1-weight_y), (1, weight_y)):
                for ox, wx in ((0, 1-weight_x), (1, weight_x)):
                    ky, kx = lower_y+dv+oy, lower_x+du+ox
                    weight = wy*wx
                    for v in np.unique(ky):
                        for u in np.unique(kx):
                            selected = (ky==v)&(kx==u)
                            pixels,support=plane(int(v),int(u))
                            view[selected] += pixels[selected]*weight[selected,None]
                            valid[selected] &= support[selected] | (weight[selected]<1e-7)
                    # Quantitative support: all used sensor centers must belong
                    # to this same physical lenslet, not a neighbouring lenslet.
                    relative = np.stack([base_x+kx-centers[..., 1], base_y+ky-centers[..., 0]], -1)@inverse.T
                    valid &= (np.max(np.abs(relative), axis=-1) <= .5) | (weight < 1e-7)
            results.append(view)
            validities.append(valid)
    return np.stack(results), np.stack(validities)


def main():
    root=Path("runs/mer3_7x7_20261110")
    output=root/"rounding_seam_diagnosis"
    output.mkdir(parents=True,exist_ok=True)
    centers=np.load(root/"calibration/mla_centers_ideal.npy")
    raw=cv2.imread(str(root/"white_capture/frame_003.tif"),-1)
    old=np.load(root/"decoded_qa/frame_003/green_views_linear.npz")["green"]
    info=json.loads((root/"calibration/calibration.json").read_text(encoding="utf-8"))
    preview_info=json.loads((root/"decoded_qa/frame_003/decode_manifest.json").read_text(encoding="utf-8"))
    rgb, valid=subpixel_views(raw, centers)
    quantitative=np.where(valid,rgb[...,1],np.nan)
    np.savez_compressed(output/"subpixel_green_views.npz",green=quantitative,valid=valid,
                        offsets_dv_du=np.array([(v,u) for v in range(-3,4) for u in range(-3,4)]))
    nearest=np.rint(centers).astype(int)
    yy,xx=np.indices(centers.shape[:2])
    rounding_phase=nearest[...,0]-7*yy
    transitions=np.array([np.flatnonzero(np.diff(rounding_phase[:,j])!=0)[0] for j in range(centers.shape[1])])
    boundary_metrics=[]
    # Compare the same physical +/-1 angular views around the exact predicted
    # rounding boundary, averaging enough columns to suppress sensor noise.
    cols=np.arange(40,centers.shape[1]-40)
    for dv in (-1,0,1):
        i=(dv+3)*7+3
        before,after=old[i],rgb[i,...,1]
        data={"dv":dv,"du":0,"subpixel_same_lenslet_support":float(valid[i].mean())}
        for name,image in (("rounded",before),("subpixel",after)):
            above=np.mean([image[transitions[cols]+k,cols] for k in (-7,-6,-5,-4)],axis=0)
            below=np.mean([image[transitions[cols]+k,cols] for k in (4,5,6,7)],axis=0)
            data[name+"_median_step_dn"]=float(np.median(below-above))
        boundary_metrics.append(data)
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False})
    fig,axes=plt.subplots(2,3,figsize=(12,8),constrained_layout=True)
    for col,dv in enumerate((-1,0,1)):
        i=(dv+3)*7+3
        for row,image in enumerate((old[i],rgb[i,...,1])):
            axes[row,col].imshow(image,cmap="gray",vmin=0,vmax=preview_info["preview_white_point_dn"],interpolation="nearest")
            axes[row,col].set(title=f"{'原整数取样' if row==0 else 'CFA保持＋亚像素角域重采样'}：v={dv:+d}, u=0",xticks=[],yticks=[])
    fig.suptitle("斜向台阶来自中心取整；同一原始白图、同一亮度尺度\n新方法先在子孔径空间补CFA，再对连续角度重采样；未平场、未模糊成图",fontsize=14)
    fig.savefig(output/"rounding_seam_before_after.png",dpi=150);plt.close(fig)
    # The native raw mosaic is reordered using its fixed CFA, never smoothed
    # directly as Bayer data to conceal the discontinuity.
    tile,gap=144,2
    sheet=np.full((5*tile+4*gap,5*tile+4*gap,3),18,np.uint8)
    balance=np.array(info["white_preview_rgb_balance"],np.float32)
    for i,image in enumerate(rgb):
        angular_row,angular_col=divmod(i,7)
        if angular_row not in range(1,6) or angular_col not in range(1,6):
            continue
        if not valid[i].all():
            raise ValueError("Inner 5x5 subpixel view lacks within-cell CFA support")
        preview=display_rgb(image*balance,preview_info["preview_white_point_dn"])
        row,col=angular_row-1,angular_col-1;y,x=row*(tile+gap),col*(tile+gap)
        sheet[y:y+tile,x:x+tile]=cv2.resize(cv2.cvtColor(preview,cv2.COLOR_RGB2BGR),(tile,tile),interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(output/"white_wigner_subpixel_inner5x5.png"),sheet)
    report={"cause":"rint of floating ideal centers changes actual native angular phase by one sensor pixel at a diagonal boundary",
            "y_rounding_boundary_rows_at_columns_0_100_200_300_400_500_638":transitions[[0,100,200,300,400,500,638]].tolist(),
            "boundary_step_comparison":boundary_metrics,"same_lenslet_support_by_view":valid.mean(axis=(1,2)).tolist(),
            "sampling":"fixed 7px anchor planes, actual sensor CFA spatial completion, then bilinear resampling across angular planes",
            "limits":"Subpixel outputs interpolate measured angular samples, not independent new rays. Cell ownership is masked before CFA completion. Extreme +/-3 pixels without within-cell interpolation support are NaN in the saved green stack; only the fully supported inner5x5 is displayed. This is a local diagnostic, not yet deployed as the acquisition decoder."}
    (output/"diagnosis.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=="__main__":main()
