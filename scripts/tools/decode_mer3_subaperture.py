"""MER3 adapter around the project's canonical floating-map remap extraction.

Gray uses current-white CFA gains and extract_selected_subapertures.
RGB is a separate display preview. No historical dark/flat is applied.
The remote bundle contains the identical canonical sampling source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from algorithms.preprocess.view_sampling import build_lattice_sampling_maps, extract_selected_subapertures


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode_native_view(raw, sy, sx):
    """Legacy integer observer for archived comparisons, not the extraction path."""
    value=raw[sy,sx].astype(np.float32)
    red=(sy%2==0)&(sx%2==0)
    blue=(sy%2==1)&(sx%2==1)
    rgb=np.zeros((*value.shape,3),np.float32)
    supported=np.ones(value.shape,bool)
    exact_errors=[]
    for channel,mask in enumerate((red,~(red|blue),blue)):
        # The known 7px lattice has occasional phase jumps when rounded; a 5x5
        # tent guarantees R/B support there, while G keeps the earlier 3x3 observer.
        taps=np.array([1,2,1] if channel==1 else [1,2,3,2,1],np.float32)
        kernel=np.outer(taps,taps)
        weight=cv2.filter2D(mask.astype(np.float32),-1,kernel,borderType=cv2.BORDER_REFLECT_101)
        numerator=cv2.filter2D(np.where(mask,value,0),-1,kernel,borderType=cv2.BORDER_REFLECT_101)
        np.divide(numerator,weight,out=rgb[...,channel],where=weight>0)
        rgb[...,channel][mask]=value[mask]
        exact_errors.append(float(np.max(np.abs(rgb[...,channel][mask]-value[mask]))))
        supported &= weight>0
    return rgb,supported,exact_errors


def read_raw(path):
    if path.suffix.lower()==".raw":
        if path.stat().st_size!=4504**2:
            raise ValueError(f"Expected 4504x4504 BayerRG8: {path}")
        raw=np.fromfile(path,np.uint8).reshape(4504,4504)
    else:
        raw=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if raw is None or raw.shape!=(4504,4504) or raw.dtype!=np.uint8:
        raise ValueError(f"Expected native uint8 4504x4504 BayerRG8: {path}")
    return raw


def display_rgb(rgb,white_point):
    linear=np.clip(rgb/white_point,0,1)
    srgb=np.where(linear<=.0031308,12.92*linear,1.055*np.power(linear,1/2.4)-.055)
    return np.rint(srgb*255).astype(np.uint8)


def balance_raw_cfa(raw,parity_means):
    """Frozen four-parity gains only; no local flat or gray demosaicing."""
    means=np.asarray(parity_means,dtype=np.float32)
    if means.shape!=(4,) or not np.isfinite(means).all() or np.any(means<=0):
        raise ValueError("Invalid frozen current-white CFA means")
    gains=means.mean()/means
    signal=raw.astype(np.float32)
    for gain,(py,px) in zip(gains,((0,0),(0,1),(1,0),(1,1))):
        signal[py::2,px::2] *= gain
    return signal,gains


def extract_gray_views(raw,centers,offsets,parity_means):
    """Use the public extraction core with unmodified floating ideal centers."""
    signal,gains=balance_raw_cfa(raw,parity_means)
    views=extract_selected_subapertures(signal,centers,offsets[:,0],offsets[:,1],flip_h=False,flip_w=False)
    return views,gains


def decode_file(path,assets,output):
    info=json.loads((assets/"calibration.json").read_text(encoding="utf-8"))
    if sha(assets/info["centers_file"])!=info["centers_sha256"]:
        raise ValueError("Center grid differs from its frozen calibration manifest")
    centers=np.load(assets/info["centers_file"])
    if centers.shape!=tuple(info["shape_rows_cols_yx"]) or not np.isfinite(centers).all():
        raise ValueError("Invalid center grid")
    offsets=np.load(assets/"angular_offsets_dv_du.npy")
    if offsets.tolist()!=[[v,u] for v in range(-3,4) for u in range(-3,4)]:
        raise ValueError("Expected all49 row-major angular offsets")
    maps_x,maps_y=build_lattice_sampling_maps(centers,offsets[:,0],offsets[:,1],flip_h=False,flip_w=False)
    if maps_x.min()<0 or maps_y.min()<0 or maps_x.max()>4502 or maps_y.max()>4502:
        raise ValueError("Floating bilinear interpolation support exceeds sensor")
    raw=read_raw(path)
    source_hash=sha(path)
    folder=output/path.stem
    if (folder/"decode_manifest.json").exists():
        previous=json.loads((folder/"decode_manifest.json").read_text(encoding="utf-8"))
        if previous["source_sha256"]!=source_hash or previous["centers_sha256"]!=info["centers_sha256"]:
            raise ValueError("Output belongs to a different source/calibration")
    (folder/"rgb").mkdir(parents=True,exist_ok=True)
    (folder/"gray").mkdir(exist_ok=True)
    gray_stack,gains=extract_gray_views(raw,centers,offsets,info["white_cfa_parity_mean_R_G1_G2_B_dn"])
    if not np.isfinite(gray_stack).all():raise ValueError("Nonfinite gray remap output")
    gray_white=float(np.percentile(gray_stack[24],99))
    if gray_white<=0:raise ValueError("No positive gray display range")

    # DISPLAY ONLY: this RGB array never enters the quantitative gray observer.
    sensor_rgb=cv2.cvtColor(raw,cv2.COLOR_BayerRGGB2RGB).astype(np.float32)
    balance=np.asarray(info["white_preview_rgb_balance"],np.float32)
    center_rgb=cv2.remap(sensor_rgb,maps_x[24],maps_y[24],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    rgb_white=float(np.percentile((center_rgb*balance)@np.array([.2126,.7152,.0722],np.float32),99))
    if rgb_white<=0:raise ValueError("No positive RGB display range")
    tile,label=160,23
    rgb_sheet=np.full((7*(tile+label),7*tile,3),23,np.uint8)
    gray_sheet=rgb_sheet.copy()
    thumb_tile,thumb_gap=144,2
    thumb_side=7*thumb_tile+6*thumb_gap
    wigner=np.full((thumb_side,thumb_side),18,np.uint8)
    response=np.empty((7,7),float)
    rows=[]
    for i,(dv,du) in enumerate(offsets):
        rgb=cv2.remap(sensor_rgb,maps_x[i],maps_y[i],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        preview=display_rgb(rgb*balance,rgb_white)
        gray_preview=np.rint(np.clip(gray_stack[i]/gray_white,0,1)*255).astype(np.uint8)
        name=f"v{int(dv):+d}_u{int(du):+d}.png"
        if not cv2.imwrite(str(folder/"rgb"/name),cv2.cvtColor(preview,cv2.COLOR_RGB2BGR)):
            raise OSError("Could not write RGB preview")
        if not cv2.imwrite(str(folder/"gray"/name),gray_preview):raise OSError("Could not write gray preview")
        row,col=divmod(i,7)
        x,y=col*tile,row*(tile+label)
        rgb_sheet[y+label:y+label+tile,x:x+tile]=cv2.resize(cv2.cvtColor(preview,cv2.COLOR_RGB2BGR),(tile,tile),interpolation=cv2.INTER_AREA)
        gray_sheet[y+label:y+label+tile,x:x+tile]=cv2.cvtColor(cv2.resize(gray_preview,(tile,tile),interpolation=cv2.INTER_AREA),cv2.COLOR_GRAY2BGR)
        for sheet in (rgb_sheet,gray_sheet):
            cv2.putText(sheet,f"v={dv:+d} u={du:+d}",(x+6,y+16),cv2.FONT_HERSHEY_SIMPLEX,.43,(235,235,235),1,cv2.LINE_AA)
        ty,tx=row*(thumb_tile+thumb_gap),col*(thumb_tile+thumb_gap)
        wigner[ty:ty+thumb_tile,tx:tx+thumb_tile]=cv2.resize(gray_preview,(thumb_tile,thumb_tile),interpolation=cv2.INTER_AREA)
        response[row,col]=float(gray_stack[i].mean())
        rows.append({"view_index":i,"dv":int(dv),"du":int(du),
                     "finite_fraction":float(np.isfinite(gray_stack[i]).mean()),"gray_mean_dn":float(gray_stack[i].mean()),
                     "sensor_min_yx":[float(maps_y[i].min()),float(maps_x[i].min())],
                     "sensor_max_yx":[float(maps_y[i].max()),float(maps_x[i].max())]})
        if i==24:
            cv2.imwrite(str(folder/"center_rgb.png"),cv2.cvtColor(preview,cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(folder/"center_gray.png"),gray_preview)
    np.savez_compressed(folder/"gray_views_linear.npz",gray=gray_stack,offsets_dv_du=offsets)
    cv2.imwrite(str(folder/"all49_rgb_sheet.jpg"),rgb_sheet,[cv2.IMWRITE_JPEG_QUALITY,94])
    cv2.imwrite(str(folder/"all49_gray_sheet.jpg"),gray_sheet,[cv2.IMWRITE_JPEG_QUALITY,94])
    cv2.imwrite(str(folder/"white_wigner_thumbnail.png"),wigner)
    result={
        "status":"49_CANONICAL_FLOAT_REMAP_VIEWS_EXTRACTED","source":str(path.resolve()),"source_sha256":source_hash,
        "centers_sha256":info["centers_sha256"],"shape_views_rows_cols":list(gray_stack.shape),
        "offset_order":"row-major dv then du, both -3..+3; center index24",
        "gray_stack":"gray_views_linear.npz: key gray, float32 CFA-balanced intensity DN; mixed CFA, NOT green-only; no display normalization",
        "cfa_parity_gains_R_G1_G2_B":gains.tolist(),
        "processing":"algorithms.preprocess.view_sampling.extract_selected_subapertures: float ideal centers, lattice-direction offsets, cv2.remap INTER_LINEAR BORDER_REPLICATE; no coordinate rounding",
        "sampling_core_sha256":sha(Path(build_lattice_sampling_maps.__code__.co_filename)),
        "sampling_maps_sha256":hashlib.sha256(maps_x.tobytes()+maps_y.tobytes()).hexdigest(),
        "rgb_preview":"Display only: explicit COLOR_BayerRGGB2RGB then identical float maps; conventional demosaic smooths microimage edges; not the disparity observer",
        "preview":"Shared center P99 scales; RGB only uses current global color balance and sRGB display; no per-view normalization",
        "preview_white_point_dn":rgb_white,"gray_preview_white_point_dn":gray_white,
        "white_gray_response_by_dv_du_dn":response.tolist(),"dark_and_flat":"none; no historical photometric maps applied",
        "views":rows,"numpy_version":np.__version__,"opencv_version":cv2.__version__,
        "limits":"All49 use established subpixel extraction. Current matched dark/full flat and chessboard geometry remain uncalibrated; white data do not prove optical clarity, K/D or metric depth.",
    }
    (folder/"decode_manifest.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({"file":path.name,"status":result["status"],"shape":result["shape_views_rows_cols"],
                      "min_finite_fraction":min(r["finite_fraction"] for r in rows),"output":str(folder.resolve())}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True,help="Native RAW/TIFF file or a folder of native frames")
    p.add_argument("--assets",type=Path,required=True,help="Frozen current calibration directory")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    cv2.setNumThreads(4)
    if args.input.is_dir():
        files=sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in (".raw",".tif",".tiff")
                     and p.name not in ("white_mean.tif",))
    else:files=[args.input]
    if not files:raise ValueError("No native RAW files found")
    for path in files:decode_file(path,args.assets,args.output)


if __name__=="__main__":main()
