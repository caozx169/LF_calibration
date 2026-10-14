"""E37: read-only replay of historical texture/SL shift maps.

The saved maps used all texture images; these measurements are in-sample
diagnostics, not independent holdout or absolute-depth certification. Only two
side pages and fixed sparse pixels/patches are evaluated. Giant saved interp
arrays are memory-mapped, never loaded together or rewritten.
"""
from __future__ import annotations

from configs.contracts import resolve_runtime_path

from configs.contracts import RUNS_ROOT

import argparse
import collections
import csv
import json
import re
import struct
from pathlib import Path

import cv2
import numpy as np
import scipy.io
import tifffile
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[3]
OUT=RUNS_ROOT / 'calibration/20261009_texture_sl_e37/legacy_replay'
DATASETS=('20241013','20241111','20241126')
SIDE_PAGES=(0,2)
RAW9=(22,31,38,39,40,41,42,49,58)


def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def csv_write(p,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(p).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})


def read_j(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def v5_memmaps(path):
    """Read uncompressed MAT-v5 array tags and expose real numeric payloads.

    The supported source assets were written by scipy.savemat without
    compression. Unsupported tags raise, rather than loading a giant fallback.
    """
    path=Path(path);out={}
    with path.open('rb') as f:
        header=f.read(128)
        if header[126:128]!=b'IM':raise ValueError('Expected little-endian uncompressed MAT-v5')
        def tag():
            raw=f.read(8)
            if len(raw)<8:raise EOFError
            t,n=struct.unpack('<II',raw)
            if t>>16:return t&65535,t>>16,raw[4:4+(t>>16)],None
            return t,n,None,f.tell()
        def element():
            t,n,small,offset=tag()
            if small is not None:return t,small,offset
            a=f.read(n);f.seek((-n)%8,1);return t,a,offset
        while f.tell()<path.stat().st_size:
            t,n,small,off=tag()
            end=f.tell()+n+((-n)%8)
            if t!=14:raise ValueError(f'Expected miMATRIX, got type {t}; giant compressed arrays unsupported')
            _,flags,_=element();_,dims,_=element();_,name,_=element()
            shape=tuple(struct.unpack('<'+'i'*(len(dims)//4),dims));name=name.decode('ascii')
            rt,rn,rs,ro=tag()
            dtypes={7:'<f4',9:'<f8',3:'<i2',4:'<u2',5:'<i4',6:'<u4',1:'i1',2:'u1'}
            if rs is not None or rt not in dtypes:raise ValueError('Unsupported real payload tag')
            if rn!=int(np.prod(shape))*np.dtype(dtypes[rt]).itemsize:raise ValueError('MAT shape/payload byte mismatch')
            out[name]={'array':np.memmap(path,dtype=dtypes[rt],mode='r',offset=ro,shape=shape,order='F'),
                       'shape':list(shape),'data_offset_bytes':ro,'data_bytes':rn,'dtype':dtypes[rt]}
            f.seek(end)
    return out


def sparse_from_small(control,view,ys,xs,hw):
    """Separable original F.interpolate, without a full HxWx2 output map."""
    h,w=hw;ctrl=torch.tensor(np.asarray(control[view:view+1]),dtype=torch.float32)
    ux=np.unique(xs);ix=np.searchsorted(ux,xs)
    # The first pass retains the original control rows, the second retains
    # only queried columns. Both use exactly the original bicubic convention.
    horizontal=F.interpolate(ctrl,size=(ctrl.shape[-2],w),mode='bicubic',align_corners=True)
    selected=horizontal[:,:,:,torch.tensor(ux,dtype=torch.int64)]
    vertical=F.interpolate(selected,size=(h,len(ux)),mode='bicubic',align_corners=True)
    return vertical[0,:,torch.tensor(ys,dtype=torch.int64),torch.tensor(ix,dtype=torch.int64)].T.numpy()


def sample_image(im,xy):
    h,w=im.shape
    grid=torch.tensor(xy,dtype=torch.float32).clone()
    grid[:,0]=2*(grid[:,0]/(w-1)-.5);grid[:,1]=2*(grid[:,1]/(h-1)-.5)
    return F.grid_sample(torch.from_numpy(np.ascontiguousarray(im))[None,None],grid[None,:,None,:],
        mode='bilinear',padding_mode='zeros',align_corners=True)[0,0,:,0].numpy()


def page(path,k):
    with tifffile.TiffFile(path) as tf:return tf.pages[k].asarray()


def fixed_grid(hw,ny=37,nx=43,pad=20):
    h,w=hw;ys=np.rint(np.linspace(pad,h-1-pad,ny)).astype(int);xs=np.rint(np.linspace(pad,w-1-pad,nx)).astype(int)
    yy,xx=np.meshgrid(ys,xs,indexing='ij');return yy.ravel(),xx.ravel()


def map_points(mm,view,ys,xs):return np.stack([mm[view,c,ys,xs] for c in (0,1)],axis=1)


def stats(x):
    x=np.asarray(x);x=x[np.isfinite(x)]
    if not len(x):return {'n':0}
    return {'n':len(x),'min':float(x.min()),'p05':float(np.percentile(x,5)),
            'median':float(np.median(x)),'p95':float(np.percentile(x,95)),'max':float(x.max()),'mean':float(x.mean())}


def anchor():
    rows=[];sources=[]
    for dataset in ('20241111','20241126'):
        root=Path('D:/BBNC/Dataset')/dataset;mp=root/'lf/calibration/shiftmap.mat'
        mapped=v5_memmaps(mp);small=mapped['shiftmap']['array'];full=mapped['shiftmap_interp']['array']
        small_independent=scipy.io.loadmat(mp,variable_names=['shiftmap'])['shiftmap']
        sources.append({'dataset':dataset,'path':str(mp),'variables':{k:{a:b for a,b in v.items() if a!='array'} for k,v in mapped.items()},
            'small_memmap_vs_scipy_max_abs':float(np.max(np.abs(small-small_independent))),
            'image_intensity_unit':'stored chosenviews float32 intensity after White division and p99.9 normalization/clipping; not raw DN',
            'source_intensity_producer':'D:/BBNC/LF_calibration/script/extractview.m'})
        folder=root/'lf/calibration/characterboard/chosenviews'
        raw=next(p for p in sorted(folder.glob('*.tif')) if re.fullmatch(r'\d+\.tif',p.name));warp=raw.with_name(raw.stem+'_warp.tif')
        center=page(raw,4);saved_center=page(warp,4);hw=center.shape;ys,xs=fixed_grid(hw)
        native_stack=root/'raw/lf/characterboard'/raw.name
        if native_stack.exists():
            sources[-1]['chosen_to_raw81_checked_pages']=[]
            for k in (0,2,4):
                cp=page(raw,k);rp=page(native_stack,RAW9[k])
                sources[-1]['chosen_to_raw81_checked_pages'].append({'chosen_page0':k,'raw81_page0':RAW9[k],
                    'same_shape':cp.shape==rp.shape,
                    'raw81_minus_chosenviews_max_abs_in_different_units':float(np.max(np.abs(cp[ys,xs]-rp[ys,xs]))),
                    'intensity_equality_required':False,
                    'boundary':'Raw81 and chosenviews have different White/normalization/clipping domains; page identity is independently checked in shared manifest.'})
        for chosen_page in SIDE_PAGES:
            view=chosen_page if chosen_page<4 else chosen_page-1
            original=page(raw,chosen_page);saved=page(warp,chosen_page)
            offsets=map_points(full,view,ys,xs);reconstructed=sparse_from_small(small,view,ys,xs,hw)
            direct=F.interpolate(torch.tensor(np.asarray(small[view:view+1])),size=hw,mode='bicubic',align_corners=True)
            direct_values=direct[0,:,torch.tensor(ys),torch.tensor(xs)].T.numpy().copy()
            direct_bytes=direct.numel()*direct.element_size();del direct
            xy=np.stack([xs,ys],axis=1).astype(np.float32)
            using_saved=sample_image(original,xy-offsets);using_small=sample_image(original,xy-reconstructed)
            target=saved[ys,xs]
            row={'dataset':dataset,'raw_path':str(raw),'warp_path':str(warp),'chosen_page0':chosen_page,
                'shiftmap_side_index0':view,'fixed_sparse_pixels':len(xs),'shape_hw':list(hw),
                'saved_interp_vs_small_reinterpolate_abs':stats(np.abs(offsets-reconstructed)),
                'sparse_separable_vs_direct_F_interpolate_max_abs_px':float(np.max(np.abs(reconstructed-direct_values))),
                'direct_F_interpolate_vs_saved_interp_max_abs_px':float(np.max(np.abs(direct_values-offsets))),
                'largest_dense_interpolation_constructed_one_view_bytes':direct_bytes,
                'replay_saved_interp_vs_saved_warp_abs_stored_intensity':stats(np.abs(using_saved-target)),
                'replay_small_reinterpolate_vs_saved_warp_abs_stored_intensity':stats(np.abs(using_small-target)),
                'saved_center_equal_all_pixels':bool(np.array_equal(center,saved_center)),
                'saved_center_max_abs_stored_intensity':float(np.max(np.abs(center-saved_center))),
                'intensity_unit':'stored chosenviews normalized float32, not camera DN'}
            rows.append(row)
            print('ANCHOR',dataset,chosen_page,'map',row['saved_interp_vs_small_reinterpolate_abs']['max'],
                'saved-warp',row['replay_saved_interp_vs_saved_warp_abs_stored_intensity']['max'],
                'small-warp',row['replay_small_reinterpolate_vs_saved_warp_abs_stored_intensity']['max'],
                'center',row['saved_center_max_abs_stored_intensity'],flush=True)
        del mapped,small,full,small_independent
    packets=[]
    factors=np.array([(i%9-41%9,i//9-41//9) for i in [23,32,39,40,41,42,43,50,59]])
    for ds in ('20241111','20241126'):
        p=Path('D:/BBNC/Dataset')/ds/'lf/calibration/disp_depth_pairs.mat'
        d=scipy.io.loadmat(p,variable_names=['a','b','c','disparitys','pointsdepth'])
        observed=np.stack([d['disparitys'][j,:,np.abs(factors[j]).argmax(),:]/factors[j,np.abs(factors[j]).argmax()]
                           for j in range(9) if j!=4])
        abc=[float(np.asarray(d[k]).squeeze()) for k in 'abc'];a,b,c=abc
        curve=a/(d['pointsdepth']+b)+c
        packets.append({'dataset':ds,'packet_path':str(p),'disparitys_shape':list(d['disparitys'].shape),
            'pointsdepth_shape':list(d['pointsdepth'].shape),'initial_a_b_c_as_saved':abc,
            'legacy_est_normalized_D_convention':'center-minus-side projected onto positive viewfactor',
            'main_E37_observed_convention':'side-minus-center; initial saved negative-A curve is same sign as main convention',
            'as_written_initial_curve_vs_legacy_est_D_mean_abs_px':float(np.nanmean(np.abs(observed-curve))),
            'A_C_negated_initial_curve_vs_legacy_est_D_mean_abs_px':float(np.nanmean(np.abs(observed+curve))),
            'boundary':'Sign conversion belongs only to the old center-minus-side replay; do not impose it on main side-minus-center fitting.'})
    dump(OUT/'corner_packet_sign_diagnostic.json',packets)
    dump(OUT/'replay_sources.json',sources);dump(OUT/'replay_anchors.json',rows)
    csv_write(OUT/'replay_anchors.csv',rows)


def input_manifest():
    p=OUT.parent/'inputs/manifest.json'
    if p.exists():
        d=read_j(p)
        frames=d if isinstance(d,list) else d.get('frames',d.get('items'))
        if isinstance(frames,list) and len(frames)==44:return frames,str(p)
    frames=[]
    for dataset in DATASETS:
        folder=Path('D:/BBNC/Dataset')/dataset/'lf/calibration/characterboard/chosenviews'
        for p in sorted(folder.glob('*.tif'),key=lambda p:p.name):
            if not re.fullmatch(r'\d+\.tif',p.name):continue
            frames.append({'dataset':dataset,'key':p.stem,'views_path':str(p),
                'depth_raw_path':str(p.with_name(p.stem+'_z_raw.tif')),
                'depth_fill_path':str(p.with_name(p.stem+'_z_fill.tif')),
                'warp_path':str(p.with_name(p.stem+'_warp.tif')) if p.with_name(p.stem+'_warp.tif').exists() else None})
    assert len(frames)==44, f'Expected44 texture files, found{len(frames)}'
    return frames,'bounded numeric files; complete44-frame E37 shared manifest was not yet available'


def coefficients(dataset):
    root=Path('D:/BBNC/Dataset')/dataset/'lf/calibration'
    variants=[]
    pair=root/'disp_depth_pairs.mat'
    if pair.exists():
        d=scipy.io.loadmat(pair,variable_names=['a','b','c'])
        if all(k in d for k in 'abc'):
            abc=[float(np.asarray(d[k]).squeeze()) for k in 'abc']
            variants.append(('initial_pairs_as_written_convention_sensitivity',abc,str(pair)))
            variants.append(('initial_pairs_A_C_negated_for_legacy_center_minus_side',[-abc[0],abc[1],-abc[2]],str(pair)))
    p=root/'coef.mat'
    if p.exists():
        d=scipy.io.loadmat(p,variable_names=['a','b','c'])
        variants.append(('saved_final',[float(np.asarray(d[k]).squeeze()) for k in 'abc'],str(p)))
    return variants


def native_sl_statistics(dataset,key):
    # The cached XYZ have producer-specific coordinates. These are sample
    # counts/coverage, never reinterpreted as a new absolute-depth measurement.
    base=Path('D:/BBNC/Dataset')/dataset/'raw/depth/characterboard'
    paths=[base/f'{key}_{axis}.tif' for axis in 'xyz']
    if not all(p.exists() for p in paths):return {'native_sl_status':'missing_saved_XYZ','native_sl_paths':[str(p) for p in paths]}
    x,y,z=[tifffile.imread(p) for p in paths]
    valid=np.isfinite(x)&np.isfinite(y)&np.isfinite(z)&(z>0)
    valid&=~((x==0)&(y==0)&((z==0)|(z==1500)))
    result={'native_sl_status':'saved_cache_XYZ_read','native_sl_shape_hw':list(z.shape),
        'native_sl_valid_saved_pixel_count':int(valid.sum()),'native_sl_total_pixels':int(valid.size),
        'native_sl_valid_fraction':float(valid.mean()),'native_sl_saved_z_stats':stats(z[valid]),
        'native_sl_coordinate_boundary':'Producer cache z=1500-SDK_z; no reprojected fill counted as a native sample.'}
    return result


def ncc(a,b):
    a=a-a.mean(1,keepdims=True);b=b-b.mean(1,keepdims=True)
    denom=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    out=np.full(len(a),np.nan,float);m=denom>1e-10
    out[m]=(a[m]*b[m]).sum(1)/denom[m]
    return out


def photometric_rows(frame,center,raw_depth,mapped):
    if not frame.get('warp_path') or not Path(frame['warp_path']).exists() or mapped is None:return []
    dataset=frame['dataset'];h,w=center.shape;ys,xs=fixed_grid(center.shape,ny=48,nx=64,pad=24)
    valid=np.isfinite(raw_depth[ys,xs])&(raw_depth[ys,xs]>0)
    ys,xs=ys[valid],xs[valid]
    if not len(xs):return []
    z=raw_depth[ys,xs];xy=np.stack([xs,ys],axis=1).astype(np.float32)
    yy,xx=np.meshgrid(np.arange(-3,4),np.arange(-3,4),indexing='ij')
    delta=np.stack([xx.ravel(),yy.ravel()],axis=1).astype(np.float32)
    center_patch=center[(ys[:,None]+delta[None,:,1]).astype(int),(xs[:,None]+delta[None,:,0]).astype(int)]
    center_scale=max(float(np.nanmax(center[16:-16,16:-16])),1e-12)
    cp=np.clip(center_patch/center_scale,0,1);texture=cp.std(1)
    radial=np.sqrt(((xs-(w-1)/2)/(w/2))**2+((ys-(h-1)/2)/(h/2))**2)
    rows=[]
    for chosen_page in SIDE_PAGES:
        side=chosen_page if chosen_page<4 else chosen_page-1
        raw=page(frame['views_path'],chosen_page);warped=page(frame['warp_path'],chosen_page)
        raw_scale=max(float(np.nanmax(raw[16:-16,16:-16])),1e-12)
        # Map order follows old apply source, after excluding the central page.
        raw_page=RAW9[chosen_page];v,u=divmod(raw_page,9);factor=np.array([u-4,v-4],np.float32)
        offsets=map_points(mapped['shiftmap_interp']['array'],side,ys,xs)
        patch_y=(ys[:,None]+delta[None,:,1]).astype(int)
        patch_x=(xs[:,None]+delta[None,:,0]).astype(int)
        patch_offsets=map_points(mapped['shiftmap_interp']['array'],side,patch_y.ravel(),patch_x.ravel()).reshape(-1,49,2)
        for coef_policy,abc,source in coefficients(dataset):
            a,b,c=abc;D=a/(z+b)+c
            q=xy-D[:,None]*factor[None]
            all_xy=q[:,None,:]+delta[None]
            one_step_xy=all_xy-patch_offsets
            m=np.isfinite(all_xy).all((1,2))&np.isfinite(one_step_xy).all((1,2))
            m&=(np.min(all_xy[:,:,0],axis=1)>=16)&(np.max(all_xy[:,:,0],axis=1)<=w-17)
            m&=(np.min(all_xy[:,:,1],axis=1)>=16)&(np.max(all_xy[:,:,1],axis=1)<=h-17)
            m&=(np.min(one_step_xy[:,:,0],axis=1)>=16)&(np.max(one_step_xy[:,:,0],axis=1)<=w-17)
            m&=(np.min(one_step_xy[:,:,1],axis=1)>=16)&(np.max(one_step_xy[:,:,1],axis=1)<=h-17)
            if not m.any():continue
            pts=all_xy[m].reshape(-1,2);pts_one=one_step_xy[m].reshape(-1,2)
            rp=np.clip(sample_image(raw,pts).reshape(-1,49)/raw_scale,0,1)
            wp=np.clip(sample_image(warped,pts).reshape(-1,49)/raw_scale,0,1)
            single=np.clip(sample_image(raw,pts_one).reshape(-1,49)/raw_scale,0,1)
            target=cp[m];tex=texture[m];r=radial[m];depth=z[m]
            goodtex=tex>.01
            predictions={'raw':rp,'saved_warp_then_SL':wp,'single_step_saved_interp_plus_SL':single}
            correlations={name:ncc(pred,target) for name,pred in predictions.items()}
            common_ncc=goodtex&np.isfinite(np.stack(list(correlations.values()))).all(0)
            strata={'all_raw_depth_support':np.ones(len(r),bool),'FOV_inner_r_lt_0.5':r<.5,
                    'FOV_outer_r_ge_0.5':r>=.5,'low_texture_center_std_le_0.01':~goodtex,
                    'textured_center_std_gt_0.01':goodtex}
            for label,mask in strata.items():
                if not mask.any():continue
                for state,pred in predictions.items():
                    # L1 is at the one center pixel with an observed projected
                    # raw Z; patch neighbors are only the NCC descriptor.
                    l1=np.abs(pred[:,24]-target[:,24]);corr=correlations[state]
                    nc=mask&common_ncc
                    rows.append({'dataset':dataset,'key':frame['key'],'chosen_page0':chosen_page,'raw81_page0':raw_page,
                        'viewfactor_xy':factor.tolist(),'coef_policy':coef_policy,'coef_a_b_c':abc,'coef_source':source,
                        'state':state,'stratum':label,'raw_depth_valid_fixed_grid_centers':len(xs),'common_centers':int(mask.sum()),
                        'patch_pixels_per_center':49,'raw_valid_depth_sample_count_not_patch_pixels':int(mask.sum()),
                        'l1_normalized_mean':float(l1[mask].mean()),'ncc_textured_centers':int(nc.sum()),
                        'l1_sampling':'one center pixel per raw-depth-supported location; patch pixels are not extra SL samples',
                        'ncc_common_mask_all_three_states':True,'ncc_textured_candidates_before_common':int((mask&goodtex).sum()),
                        'ncc_textured_mean':float(corr[nc].mean()) if nc.any() else None,
                        'depth_median_mm':float(np.median(depth[mask])),'center_texture_std_median':float(np.median(tex[mask])),
                        'normalization':'center and original side cropped maxima fixed across states; same pixels/mask',
                        'scope':'all-frame old-fitted diagnostic, not independent holdout',
                        'historical_sidecar_alignment_boundary':'Fixed saved projected depth sidecar; independent dense SL projection check belongs to shared E37 inputs manifest.',
                        'guide_convention':'Legacy center-minus-side, sample at p-D*viewfactor; initial as-written policy is a known opposite-convention sensitivity diagnostic.',
                        'sampling_note':'7x7 patches use the center raw projected Z as locally constant depth; filled-only pixels excluded.'})
    return rows


def diagnose():
    frames,manifest_source=input_manifest();depth_rows=[];photo=[];mapped=None;last_dataset=None
    for frame in frames:
        dataset=frame['dataset'];key=str(frame['key']).split('/')[-1]
        frame=dict(frame,key=key)
        if dataset!=last_dataset:
            mapped=None;mp=Path('D:/BBNC/Dataset')/dataset/'lf/calibration/shiftmap.mat'
            if mp.exists():mapped=v5_memmaps(mp)
            last_dataset=dataset
        dr=tifffile.imread(frame['depth_raw_path']);df=tifffile.imread(frame['depth_fill_path'])
        rm=np.isfinite(dr)&(dr>0);fm=np.isfinite(df)&(df>0)
        with tifffile.TiffFile(resolve_runtime_path(frame['views_path'])) as tf:
            pages=len(tf.pages);center_k=6 if pages==13 else 4
            center=tf.pages[center_k].asarray()
        row={'dataset':dataset,'key':key,'views_path':frame['views_path'],'shape_hw':list(center.shape),'pages':pages,
            'center_chosen_page0':center_k,'raw_projected_depth_valid_pixels':int(rm.sum()),'raw_projected_depth_valid_fraction':float(rm.mean()),
            'fill_depth_valid_pixels':int(fm.sum()),'fill_depth_valid_fraction':float(fm.mean()),
            'fill_only_pixels':int((fm&~rm).sum()),'raw_only_pixels':int((rm&~fm).sum()),
            'fill_at_raw_valid_abs_difference':stats(np.abs(df[rm&fm]-dr[rm&fm])),
            'raw_projected_depth_stats_mm':stats(dr[rm]),'fill_depth_stats_mm':stats(df[fm]),
            'legacy_z_exact_filename_exists':Path(frame['views_path']).with_name(key+'_z.tif').exists(),
            'saved_warp_exists':bool(frame.get('warp_path') and Path(frame['warp_path']).exists()),
            'saved_shiftmap_exists':mapped is not None,
            'depth_boundary':'Projected valid pixels, filled pixels and saved native SL pixels are different denominators.'}
        row.update(native_sl_statistics(dataset,key))
        gy,gx=fixed_grid(center.shape,ny=48,nx=64,pad=24)
        supported=rm[gy,gx]
        sy,sx=gy[supported],gx[supported]
        cy=np.minimum(2,sy*3//center.shape[0]);cx=np.minimum(3,sx*4//center.shape[1])
        cellcounts=np.bincount(cy*4+cx,minlength=12)
        scale=max(float(np.nanmax(center[16:-16,16:-16])),1e-12)
        dd=np.arange(-3,4);py,px=np.meshgrid(dd,dd,indexing='ij')
        patches=center[sy[:,None]+py.ravel()[None],sx[:,None]+px.ravel()[None]]/scale
        texture=patches.std(1)
        radius=np.sqrt(((sx-(center.shape[1]-1)/2)/(center.shape[1]/2))**2+
                       ((sy-(center.shape[0]-1)/2)/(center.shape[0]/2))**2)
        row.update({'fixed_grid_requested_centers':len(gy),'raw_support_fixed_grid_centers':len(sy),
            'raw_support_fixed_grid_4x3_cell_counts':cellcounts.reshape(3,4).tolist(),
            'raw_support_grid_occupied_cells':int((cellcounts>0).sum()),
            'raw_support_inner_r_lt_0_5_centers':int((radius<.5).sum()),
            'raw_support_outer_r_ge_0_5_centers':int((radius>=.5).sum()),
            'center_7x7_normalized_texture_std':stats(texture),
            'textured_raw_support_grid_centers_std_gt_0_01':int((texture>.01).sum())})
        if row['saved_warp_exists']:
            wc=page(frame['warp_path'],center_k)
            row['saved_warp_center_equal_all_pixels']=bool(np.array_equal(center,wc))
            row['saved_warp_center_max_abs_stored_intensity']=float(np.max(np.abs(center-wc)))
        depth_rows.append(row)
        if pages==9:photo.extend(photometric_rows(frame,center,dr,mapped))
        print('FRAME',dataset,key,'raw/fill',row['raw_projected_depth_valid_fraction'],row['fill_depth_valid_fraction'],
              'native',row.get('native_sl_valid_saved_pixel_count'),'warp',row['saved_warp_exists'],flush=True)
    dump(OUT/'input_frames_used.json',{'source':manifest_source,'frames':frames})
    dump(OUT/'depth_coverage_all_frames.json',depth_rows);csv_write(OUT/'depth_coverage_all_frames.csv',depth_rows)
    dump(OUT/'photometric_allframe_diagnostic.json',photo);csv_write(OUT/'photometric_allframe_diagnostic.csv',photo)
    summary={'scope':'Historical saved all-frame field replay and SL-guided photometric diagnostics; no independent holdout.',
        'frames':len(frames),'by_dataset':dict(collections.Counter(r['dataset'] for r in depth_rows)),
        'saved_warp_frames':sum(r['saved_warp_exists'] for r in depth_rows),
        'native_SL_XYZ_available_frames':sum(r['native_sl_status']=='saved_cache_XYZ_read' for r in depth_rows),
        'center_page_unchanged_all_saved_warps':all(r.get('saved_warp_center_equal_all_pixels',True) for r in depth_rows),
        'photometric_records':len(photo),'photometric_frames':len({(r['dataset'],r['key']) for r in photo}),
        'fill_is_independent_measurement':False,'giant_interp_loaded_in_full':False,'source_production_remote_writes':False}
    dump(OUT/'summary.json',summary);print('SUMMARY',json.dumps(summary),flush=True)


def refresh_photometric():
    used=read_j(OUT/'input_frames_used.json');frames=used['frames'];photo=[];mapped=None;last=None
    for f in frames:
        frame=dict(f,key=str(f['key']).split('/')[-1]);ds=frame['dataset']
        if ds!=last:
            p=Path('D:/BBNC/Dataset')/ds/'lf/calibration/shiftmap.mat'
            mapped=v5_memmaps(p) if p.exists() else None;last=ds
        if mapped is None:continue
        dr=tifffile.imread(frame['depth_raw_path']);center=page(frame['views_path'],4)
        photo.extend(photometric_rows(frame,center,dr,mapped))
        print('PHOTO',ds,frame['key'],flush=True)
    dump(OUT/'photometric_allframe_diagnostic.json',photo);csv_write(OUT/'photometric_allframe_diagnostic.csv',photo)
    s=read_j(OUT/'summary.json');s.update(photometric_records=len(photo),photometric_L1_definition='single center pixel supported by raw projected SL Z')
    dump(OUT/'summary.json',s)


def finalize():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    depth=read_j(OUT/'depth_coverage_all_frames.json');photo=read_j(OUT/'photometric_allframe_diagnostic.json')
    for r in depth:
        if 'saved_warp_center_max_abs_DN' in r:
            r['saved_warp_center_max_abs_stored_intensity']=r.pop('saved_warp_center_max_abs_DN')
        r['chosenviews_intensity_unit']='White-corrected, p99.9-normalized/clipped float32; not camera raw DN'
    dump(OUT/'depth_coverage_all_frames.json',depth);csv_write(OUT/'depth_coverage_all_frames.csv',depth)
    used=read_j(OUT/'input_frames_used.json');coverage=[]
    for ds in DATASETS:
        rows=[r for r in depth if r['dataset']==ds]
        arr=lambda k:np.array([r[k] for r in rows],float)
        medz=np.array([r['raw_projected_depth_stats_mm']['median'] for r in rows])
        coverage.append({'dataset':ds,'files':len(rows),'image_shape_hw':rows[0]['shape_hw'],
            'per_frame_raw_projected_Z_median_range_mm':[float(medz.min()),float(medz.max())],
            'raw_projected_depth_valid_fraction':stats(arr('raw_projected_depth_valid_fraction')),
            'fill_depth_valid_fraction':stats(arr('fill_depth_valid_fraction')),
            'filled_only_pixel_fraction_median':float(np.median([r['fill_only_pixels']/np.prod(r['shape_hw']) for r in rows])),
            'native_SL_valid_saved_pixel_count':stats(arr('native_sl_valid_saved_pixel_count')),
            'raw_supported_fixed_grid_centers':stats(arr('raw_support_fixed_grid_centers')),
            'raw_supported_FOV_4x3_occupied_cells':stats(arr('raw_support_grid_occupied_cells')),
            'raw_supported_inner_FOV_center_fraction_median':float(np.median(arr('raw_support_inner_r_lt_0_5_centers')/arr('raw_support_fixed_grid_centers'))),
            'textured_raw_support_center_fraction_median':float(np.median(arr('textured_raw_support_grid_centers_std_gt_0_01')/arr('raw_support_fixed_grid_centers'))),
            'normalized_patch_std_frame_median_range':[min(r['center_7x7_normalized_texture_std']['median'] for r in rows),max(r['center_7x7_normalized_texture_std']['median'] for r in rows)],
            'saved_warp_frames':sum(r['saved_warp_exists'] for r in rows),
            'boundary':'Source files and sampled spatial cells, not independent hardware states/native measurements after filling.'})
    grouped=collections.defaultdict(list)
    for r in photo:grouped[(r['dataset'],r['key'],r['coef_policy'],r['stratum'],r['state'])].append(r)
    frame_values={}
    for key,rows in grouped.items():
        vals=[r['ncc_textured_mean'] for r in rows if r['ncc_textured_mean'] is not None]
        frame_values[key]={'L1':float(np.mean([r['l1_normalized_mean'] for r in rows])),
            'NCC':float(np.mean(vals)) if vals else None,'views':len(rows)}
    deltas=[]
    for key,raw in frame_values.items():
        ds,frame,coef,stratum,state=key
        if state!='raw':continue
        for correction in ('saved_warp_then_SL','single_step_saved_interp_plus_SL'):
            corr=frame_values[(ds,frame,coef,stratum,correction)]
            deltas.append({'dataset':ds,'key':frame,'coef_policy':coef,'stratum':stratum,'corrected_state':correction,
                'raw_L1_frame_mean':raw['L1'],'corrected_L1_frame_mean':corr['L1'],'L1_corrected_minus_raw':corr['L1']-raw['L1'],
                'raw_NCC_frame_mean':raw['NCC'],'corrected_NCC_frame_mean':corr['NCC'],
                'NCC_corrected_minus_raw':corr['NCC']-raw['NCC'] if raw['NCC'] is not None and corr['NCC'] is not None else None,
                'views':raw['views'],'scope':'old full-frame fitting diagnostic, frame equal weight; no holdout inference'})
    dg=collections.defaultdict(list)
    for r in deltas:dg[(r['dataset'],r['coef_policy'],r['stratum'],r['corrected_state'])].append(r)
    summaries=[]
    for key,rows in dg.items():
        ds,coef,stratum,state=key
        nc=[r for r in rows if r['NCC_corrected_minus_raw'] is not None]
        summaries.append({'dataset':ds,'coef_policy':coef,'stratum':stratum,'corrected_state':state,'files':len(rows),
            'raw_L1_frame_mean':float(np.mean([r['raw_L1_frame_mean'] for r in rows])),
            'corrected_L1_frame_mean':float(np.mean([r['corrected_L1_frame_mean'] for r in rows])),
            'L1_delta_frame_mean':float(np.mean([r['L1_corrected_minus_raw'] for r in rows])),
            'L1_improved_files':sum(r['L1_corrected_minus_raw']<0 for r in rows),
            'raw_NCC_frame_mean':float(np.mean([r['raw_NCC_frame_mean'] for r in nc])) if nc else None,
            'corrected_NCC_frame_mean':float(np.mean([r['corrected_NCC_frame_mean'] for r in nc])) if nc else None,
            'NCC_delta_frame_mean':float(np.mean([r['NCC_corrected_minus_raw'] for r in nc])) if nc else None,
            'NCC_improved_files':sum(r['NCC_corrected_minus_raw']>0 for r in nc),
            'scope':'All texture files evaluated against saved fitting; no historical holdout roster established, not independent validation.'})
    dump(OUT/'coverage_summary.json',coverage);csv_write(OUT/'coverage_summary.csv',coverage)
    dump(OUT/'photometric_frame_deltas.json',deltas);csv_write(OUT/'photometric_frame_deltas.csv',deltas)
    dump(OUT/'photometric_group_summary.json',summaries);csv_write(OUT/'photometric_group_summary.csv',summaries)
    shared_path=OUT.parent/'inputs/manifest.json';shared=read_j(shared_path) if shared_path.exists() else None
    own={(r['dataset'],Path(r['views_path']).name) for r in depth}
    shared_set={(r['dataset'],Path(r['views_path']).name) for r in shared['frames']} if shared else set()
    shared_by_key={(r['dataset'],Path(r['views_path']).name):r for r in shared['frames']} if shared else {}
    raw_count_diffs=[];fill_count_diffs=[];projection_anchors=[]
    for r in depth:
        other=shared_by_key.get((r['dataset'],Path(r['views_path']).name))
        if not other:continue
        st=other['depth_statistics'];raw_count_diffs.append(r['raw_projected_depth_valid_pixels']-st['raw_positive_count'])
        fill_count_diffs.append(r['fill_depth_valid_pixels']-st['fill_positive_count'])
        if st.get('native_SL_projection_anchor'):projection_anchors.append({'dataset':r['dataset'],'key':r['key'],**st['native_SL_projection_anchor']})
    dump(OUT/'shared_manifest_projection_evidence.json',{'source':str(shared_path),'per_frame_anchors_from_independent_input_agent':projection_anchors,
        'boundary':'Native-to-sidecar anchors are reused from the independent input audit, not recomputed by legacy replay.'})
    mask_groups=collections.defaultdict(list)
    for r in photo:mask_groups[(r['dataset'],r['key'],r['coef_policy'],r['stratum'],r['chosen_page0'])].append(r)
    anchors=read_j(OUT/'replay_anchors.json');sources=read_j(OUT/'replay_sources.json')
    validation={'expected_files44':len(depth)==44,'dataset_counts':dict(collections.Counter(r['dataset'] for r in depth)),
        'full44_shared_input_paths_match':own==shared_set,'raw_positive_count_vs_shared_max_abs':max(map(abs,raw_count_diffs),default=None),
        'fill_positive_count_vs_shared_max_abs':max(map(abs,fill_count_diffs),default=None),
        'native_SL_cache_available44':all(r['native_sl_status']=='saved_cache_XYZ_read' for r in depth),
        'saved_warp_center_equal30_full_pages':all(r.get('saved_warp_center_equal_all_pixels',True) for r in depth),
        'same_L1_center_count_each_state':all(len({r['common_centers'] for r in rows})==1 for rows in mask_groups.values()),
        'same_NCC_center_count_each_state':all(len({r['ncc_textured_centers'] for r in rows})==1 for rows in mask_groups.values()),
        'small_memmap_layout_independent_scipy_max_abs':max(s['small_memmap_vs_scipy_max_abs'] for s in sources),
        'saved_warp_replay_max_abs_stored_intensity':max(r['replay_saved_interp_vs_saved_warp_abs_stored_intensity']['max'] for r in anchors),
        'small_reinterpolate_vs_full_saved_map_max_abs_px':max(r['saved_interp_vs_small_reinterpolate_abs']['max'] for r in anchors),
        'sparse_vs_direct_F_interpolate_max_abs_px':max(r['sparse_separable_vs_direct_F_interpolate_max_abs_px'] for r in anchors),
        'largest_constructed_dense_map_one_view_bytes':max(r['largest_dense_interpolation_constructed_one_view_bytes'] for r in anchors),
        'independent_input_agent_dense_SL_sidecar_anchors_available':len(projection_anchors),
        'saved_warp_frames':sum(r['saved_warp_exists'] for r in depth),'field_fit_scope':'all-frame old fitting, not holdout',
        'giant_interp_arrays_loaded_in_full':False,'source_production_or_remote_writes':False}
    assert validation['expected_files44'] and validation['full44_shared_input_paths_match']
    assert validation['same_L1_center_count_each_state'] and validation['same_NCC_center_count_each_state']
    assert validation['saved_warp_replay_max_abs_stored_intensity']<1e-4
    assert validation['small_memmap_layout_independent_scipy_max_abs']==0
    assert validation['sparse_vs_direct_F_interpolate_max_abs_px']<2e-6
    validation['status']='passed';dump(OUT/'validation.json',validation)
    s=read_j(OUT/'summary.json');s.update(coverage_summary=coverage,
        validation_status=validation['status'],shared_manifest_source=str(shared_path),
        fixed_guide_policy_boundary='main observed=side-minus-center; legacy replay D=center-minus-side. Initial A/C negation only belongs to this replay convention.')
    dump(OUT/'summary.json',s)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    x=np.arange(3);axes[0].bar(x-.15,[r['raw_projected_depth_valid_fraction']['median'] for r in coverage],.3,label='raw projected Z')
    axes[0].bar(x+.15,[r['fill_depth_valid_fraction']['median'] for r in coverage],.3,label='filled Z')
    axes[0].set_xticks(x,[r['dataset'] for r in coverage]);axes[0].set(ylabel='Median fraction of LF image pixels',title='Filling does not add native SL samples');axes[0].legend()
    selected=[r for r in summaries if r['stratum']=='all_raw_depth_support' and r['corrected_state']=='saved_warp_then_SL' and r['coef_policy']!='initial_pairs_as_written_convention_sensitivity']
    for i,r in enumerate(selected):
        axes[1].plot([0,1],[r['raw_L1_frame_mean'],r['corrected_L1_frame_mean']],'-o',label=r['dataset']+' / '+('initial sign-converted' if r['coef_policy'].startswith('initial') else 'saved final'))
    axes[1].set_xticks([0,1],['Raw','Saved warp + SL guide']);axes[1].set(ylabel='Normalized L1, file equal weight',title='Old all-file fit diagnostics; no holdout')
    axes[1].legend(fontsize=7);axes[1].grid(alpha=.2);fig.tight_layout();fig.savefig(OUT/'legacy_replay_diagnostics.png',dpi=160);plt.close(fig)
    print('COVERAGE',json.dumps(coverage),flush=True)
    print('PHOTO',json.dumps(selected),flush=True)
    print('VALIDATION',json.dumps(validation),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['anchor','diagnose','refresh-photo','finalize'],default='anchor');a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);cv2.setNumThreads(1)
    with torch.inference_mode():
        if a.phase=='anchor':anchor()
        elif a.phase=='diagnose':diagnose()
        elif a.phase=='finalize':finalize()
        else:refresh_photometric()


if __name__=='__main__':main()
