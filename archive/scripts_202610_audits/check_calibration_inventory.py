"""Uniform non-mutating checks on registered calibration assets and headers."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import struct
import sys
import numpy as np
import tifffile
from scipy.io import loadmat

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from audit_calibration_inventory import dump, csvwrite


def bmp_header(path):
    with path.open('rb') as f: h = f.read(54)
    if len(h) < 54 or h[:2] != b'BM': return {'ok': False, 'reason': 'BMP header missing/short'}
    declared, offset = struct.unpack_from('<I', h, 2)[0], struct.unpack_from('<I', h, 10)[0]
    width, height, planes, bpp, compression = struct.unpack_from('<iiHHI', h, 18)
    size = path.stat().st_size
    minimum = offset + ((abs(width) * bpp + 31) // 32) * 4 * abs(height)
    ok = planes == 1 and width > 0 and height != 0 and (compression != 0 or size >= minimum)
    return {'ok': bool(ok), 'width': width, 'height': height, 'bpp': bpp, 'compression': compression,
            'bytes': size, 'declared_bytes': declared, 'minimum_bytes_uncompressed': minimum,
            'reason': 'header/layout check only; pixel corruption not excluded' if ok else 'invalid geometry or truncated uncompressed BMP'}


def field_checks(path, coefpath):
    keys = ['impts2d_valid','depths_valid','uv_offsets','uvs','viewidxs','norm_disparitys','norm_disparitys_valid','fieldoffset','a','b','c','image_size','valid_files','block_fallback_mask','block_sample_count','uv_index_base']
    m = loadmat(path, variable_names=keys)
    uv = m['uv_offsets'].astype(float); ci = np.flatnonzero(np.all(uv == 0, axis=1))
    if len(ci) != 1: return {'path': str(path), 'error': 'no unique center view'}
    ci = int(ci[0]); pts = m['impts2d_valid']; z = m['depths_valid'].reshape(-1)
    shift = (pts - pts[:, :, ci:ci+1]).transpose(2, 0, 1)
    norm2 = (uv ** 2).sum(1); noncenter = norm2 > 0
    expected = np.zeros((len(uv), len(z)))
    expected[noncenter] = (shift[noncenter,:,0] * uv[noncenter,1,None] + shift[noncenter,:,1] * uv[noncenter,0,None]) / norm2[noncenter,None]
    stored = m['norm_disparitys']; finite = np.isfinite(expected) & np.isfinite(stored) & m['norm_disparitys_valid'].astype(bool)
    error = np.abs(expected[finite] - stored[finite])
    idx = m['viewidxs'].reshape(-1); uvabs = m['uvs'].astype(int)
    # The current configured angular grid is 9x9 and MAT indices are 1-based.
    expected_idx = (uvabs[:,0] - 1) * 9 + uvabs[:,1]
    result = {'path': str(path), 'center_local_zero_based': ci, 'center_stack_matlab': int(idx[ci]),
              'view_index_matches_vu_row_major_1based': bool(np.array_equal(idx, expected_idx)),
              'norm_disparity_max_abs_difference': float(error.max()) if len(error) else None,
              'normalization_matches_stored': bool(len(error) and error.max() < 1e-8),
              'source_corners': len(z), 'valid_depth_corners': int(np.sum(np.isfinite(z) & (z > 0))),
              'source_stacks': int(m['valid_files'].size), 'accepted_stacks': int(m['valid_files'].sum()),
              'field_shape': list(m['fieldoffset'].shape), 'center_field_max_abs': float(np.max(np.abs(m['fieldoffset'][:,:,ci,:]))),
              'b_zero': bool(np.all(m['b'] == 0)), 'block_fallback_count': int(m.get('block_fallback_mask', np.zeros(1)).sum())}
    a = np.asarray(m['a']); c = np.asarray(m['c'])
    if coefpath.exists():
        cm = loadmat(coefpath, variable_names=['a','b','c'])
        result['runtime_coef'] = {k: np.asarray(v).tolist() for k,v in cm.items() if not k.startswith('__')}
        result['exported_coef_is_negative_internal'] = bool(np.allclose(cm['a'], -a) and np.allclose(cm['c'], -c))
    h,w = map(int,m['image_size'].reshape(-1)); xy = pts[:,:,ci]
    mask = np.all(np.isfinite(xy),axis=1) & np.isfinite(z) & (z > 0)
    xyz = np.c_[xy[mask,0]-1,xy[mask,1]-1,z[mask]]
    zbins = np.linspace(z[mask].min(),z[mask].max(),6)
    hist,_ = np.histogramdd(xyz,bins=[np.linspace(0,w,5),np.linspace(0,h,4),zbins])
    result.update(spatial_depth_4x3x5_counts=hist.astype(int).tolist(), spatial_depth_occupied=int(np.count_nonzero(hist)), spatial_depth_total=60, depth_bin_edges_mm=zbins.tolist(), depth_coverage_scope='stored accepted field corners; within-batch equal-width depth bins; not full capture coverage or a pass threshold')
    valid = finite & np.isfinite(z)[None,:] & (z[None,:]>0)
    pred = float(a.reshape(-1)[0]) / np.where(z>0,z,np.nan) + float(c.reshape(-1)[0])
    residual = stored - pred[None,:]
    result['raw_disparity_residual_stored_curve'] = {'n': int(valid.sum()),'rmse_px_per_angular_step':float(np.sqrt(np.mean(residual[valid]**2))), 'note':'raw uncorrected observations vs stored central curve; in-sample diagnostic, not depth accuracy'}
    return result


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--inventory',type=Path,required=True); opts=ap.parse_args()
    cfgs=json.loads((opts.inventory/'configured_datasets.json').read_text(encoding='utf-8'))
    assets=json.loads((opts.inventory/'assets.json').read_text(encoding='utf-8'))
    camchecks=[]; fixtures=[]
    for asset in assets:
        if 'pytest' in asset['path'].lower(): fixtures.append(asset['path']); continue
        if 'K' not in asset: continue
        k=np.asarray(asset['K'],dtype=float)
        row={'path':asset['path'],'K_shape':list(k.shape),'K_finite':bool(np.isfinite(k).all())}
        if k.shape == (3,3): row.update(fx=float(k[0,0]),fy=float(k[1,1]),cx=float(k[0,2]),cy=float(k[1,2]),positive_focal=bool(k[0,0]>0 and k[1,1]>0))
        if 'T' in asset:
            t=np.asarray(asset['T'],dtype=float)
            if t.shape == (4,4):
                r=t[:3,:3]
                row.update(R_det=float(np.linalg.det(r)),R_orthogonality_max=float(np.max(np.abs(r.T@r-np.eye(3)))),T_homogeneous_bottom=bool(np.allclose(t[3],[0,0,0,1])))
                if 'P' in asset and np.asarray(asset['P']).shape==(3,4) and k.shape==(3,3): row['P_minus_KT_max_abs']=float(np.max(np.abs(np.asarray(asset['P']) - k @ t[:3])))
        camchecks.append(row)
    sets=[]; fields=[]; header_errors=[]; bmp_errors=[]; bmp_count=0
    for item in cfgs:
        cfg=item['config']; name=cfg['dataset_name']; print('CHECK',name,flush=True)
        for ss in item['sets']:
            shapes={}; zshapes={}; errors=[]
            for sr in ss['sample_rows']:
                p=Path(sr['public'])
                try:
                    with tifffile.TiffFile(p) as f: shape=tuple(f.series[0].shape)
                    shapes[str(shape)]=shapes.get(str(shape),0)+1
                    if sr['z_exists']:
                        with tifffile.TiffFile(p.with_name(p.stem+'_z_proj.tif')) as f: zshape=tuple(f.series[0].shape)
                        zshapes[str(zshape)]=zshapes.get(str(zshape),0)+1
                        if zshape != shape[-2:]: errors.append({'sample':sr['stem'],'problem':'depth_vs_stack_shape_mismatch'})
                except Exception as e: errors.append({'sample':sr['stem'],'problem':str(e)})
                for bp in sr['raw_image_files']:
                    if Path(bp).suffix.lower()=='.bmp':
                        bmp_count+=1; br=bmp_header(Path(bp))
                        if not br['ok']: bmp_errors.append({'path':bp,**br})
            row={k:ss[k] for k in ['name','kind','input','output','input_exists','output_exists','stacks','missing_z','stale_z','missing_source_directory','missing_mpdat']}
            row.update(dataset=name,stack_header_shapes=shapes,depth_header_shapes=zshapes,header_errors=errors)
            sets.append(row); header_errors.extend(errors)
        root=Path(cfg['paths']['output_root']); fp=root/'field_calib_assets'/'field_calibration.mat'
        if fp.exists(): fields.append({'dataset':name,**field_checks(fp,fp.with_name('coef.mat'))})
    result={'scope':'read-only math/header checks; no refitting, full pixel decode, inference, acquisition or source mutation','camera_assets':camchecks,'synthetic_fixture_assets':fixtures,'configured_sets':sets,'field_checks':fields,'raw_bmp_header_checks':bmp_count,'raw_bmp_header_errors':bmp_errors,'header_errors':header_errors}
    dump(opts.inventory/'checks.json',result)
    csvwrite(opts.inventory/'configured_set_checks.csv',sets,['dataset','name','kind','input','output','stacks','stack_header_shapes','depth_header_shapes','input_exists','missing_source_directory','missing_mpdat','missing_z','stale_z','header_errors'])
    print(json.dumps({'camera_assets':len(camchecks),'fixture_assets':len(fixtures),'field_assets':len(fields),'stack_header_errors':len(header_errors),'raw_bmp_checks':bmp_count,'raw_bmp_header_errors':len(bmp_errors),'stale_z_files':sum(len(x['stale_z']) for x in sets)}),flush=True)


if __name__=='__main__':main()
