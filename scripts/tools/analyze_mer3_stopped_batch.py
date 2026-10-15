"""Evaluate a new MER3 RAW batch with frozen grids and nominal LF slopes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw

from scripts.tools.inspect_mer3_assembly import green_view
from scripts.tools.inspect_mer3_checkerboard_batch import canonical_grid, detect_known_board, sensor_board_stats
from scripts.tools.inspect_lf_checkerboard_trial import align_corner_order
from scripts.tools.validate_mer3_centers_geometry import depth_fit

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--stage', choices=['preview', 'detect', 'analyze'], required=True)
    p.add_argument('--square-mm', type=float, default=20)
    p.add_argument('--raw-glob', default='*.raw')
    p.add_argument('--extra-centers', type=Path)
    args = p.parse_args()
    cv2.setNumThreads(4)
    out = args.root / 'analysis'
    out.mkdir(exist_ok=True)
    files = sorted((args.root / 'source_raw').glob(args.raw_glob))
    assert files and all(f.stat().st_size == 4504**2 for f in files)
    paths = [Path('runs/mer3_7x7_20261010/capture_20261010_162124/white_analysis/mla_centers_white_candidate_yx.npy'),
             Path('runs/mer3_7x7_20261012_center_validation/centers_aperture_06_yx.npy')]
    names = ['old_white_phase', 'small_aperture_pupil_center']
    if args.extra_centers:
        paths.append(args.extra_centers)
        names.append('current_foam_phase')
    grids = [np.rint(np.load(f)[2:-2, 2:-2]).astype(np.int32) for f in paths]
    assert all(g.min() >= 3 and g.max() <= 4500 for g in grids)
    offsets = [(0, 0)] + [(0, u) for u in [-3,-2,-1,1,2,3]] + [(v, 0) for v in [-3,-2,-1,1,2,3]]
    dark = np.zeros((4504,4504), np.float32)
    if args.stage in ['preview', 'detect']:
        corners = np.full((len(files), len(grids), 13, 8, 11, 2), np.nan, np.float32)
        montage = Image.new('RGB', (6*320, ((len(files)+5)//6)*345), 'white')
        draw = ImageDraw.Draw(montage)
        audit = []
        for i, f in enumerate(files):
            raw = np.fromfile(f, np.uint8).reshape(4504,4504)
            central = green_view(raw, dark, None, None, grids[0], 0, False)
            tile = Image.fromarray(central).resize((320,320))
            x,y = (i%6)*320, (i//6)*345
            montage.paste(tile, (x,y+25)); draw.text((x+5,y+5), f'{i+1:02d} {f.name[12:21]}', fill='black')
            row = {'index':i+1, 'filename':f.name, 'bytes':f.stat().st_size,
                   'raw_saturated_fraction':float(np.mean(raw==255)), 'raw_mean':float(raw.mean())}
            if args.stage == 'detect':
                for j, grid in enumerate(grids):
                    ref = None
                    for k, (dv,du) in enumerate(offsets):
                        gray = green_view(raw, dark, None, None, grid + [dv,du], 0, False)
                        found,_ = detect_known_board(gray)
                        found = canonical_grid(found)
                        if found is not None:
                            if k == 0:
                                ref = found
                            corners[i,j,k] = align_corner_order(found, ref) if ref is not None else found
                        if k == 0:
                            overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                            if found is not None:
                                cv2.drawChessboardCorners(overlay,(11,8),found.reshape(-1,1,2),True)
                            cv2.imwrite(str(out/f'board_{i+1:02d}_{names[j]}.png'),overlay)
                row['complete_grids_by_case'] = np.isfinite(corners[i]).all(axis=(2,3,4)).sum(axis=1).tolist()
                np.save(out/'corners_xy.npy',corners)
            audit.append(row)
            print(json.dumps(row),flush=True)
        montage.save(out/'contact_sheet.png')
        dump(out/'source_audit.json', {'frames':audit,'grid_sources':[str(f.resolve()) for f in paths],
             'offsets_dv_du':offsets,'cases':names,'observer':'Native CFA green, normalized spatial tent completion, no dark subtraction or flat; exposure/gain unknown.'})
        return
    corners = np.load(out/'corners_xy.npy')
    audit=json.loads((out/'source_audit.json').read_text(encoding='utf-8'))
    assert audit['cases']==names and [r['filename'] for r in audit['frames']]==[f.name for f in files]
    assert audit['grid_sources']==[str(f.resolve()) for f in paths]
    assert corners.shape == (len(files),len(grids),13,8,11,2)
    board_audit=[]
    for i,f in enumerate(files):
        if np.isfinite(corners[i,0,0]).all():
            raw=np.fromfile(f,np.uint8).reshape(4504,4504)
            board_audit.append({'index':i+1,**sensor_board_stats(raw,np.load(paths[0])[2:-2,2:-2],corners[i,0,0])})
    dump(out/'board_exposure_audit.json',board_audit)
    yy,xx = np.mgrid[:8,:11]
    obj = np.stack([xx,yy,np.zeros_like(xx)],-1).reshape(-1,3).astype(np.float32)*args.square_mm
    h,w = grids[0].shape[:2]
    k0 = np.array([[25/(.00274*6.999689),0,(w-1)/2],[0,25/(.00274*6.999689),(h-1)/2],[0,0,1.]])
    flags = cv2.CALIB_USE_INTRINSIC_GUESS|cv2.CALIB_FIX_ASPECT_RATIO|cv2.CALIB_FIX_PRINCIPAL_POINT|cv2.CALIB_ZERO_TANGENT_DIST|cv2.CALIB_FIX_K2|cv2.CALIB_FIX_K3
    result = {'files':[f.name for f in files], 'square_mm':args.square_mm, 'cases':{},
              'theory':{'main_f_mm':25,'pixel_um':2.74,'mla_f_um':27,'baseline_step_mm':25*2.74/27,
              'nominal_pm1_px_m':float(k0[0,0]*(2*25*2.74/27)/1000),
              'f_number_range':[2,2.8], 'pupil_image_diameter_sensor_px_range':[27/(2.8*2.74),27/(2*2.74)]},
              'limits':['PnP depths are inferred, not independent measured distances.',
              'Frozen earlier grids; no new white calibration. No dark or flat correction.',
              'LOO holds out disparity regression only; K uses all detected central boards.',
              'Nominal aperture suggests +/-2 can clip at F2.8 and +/-3 is outside the pupil.']}
    fig, axes = plt.subplots(2,2,figsize=(12,9),constrained_layout=True)
    for j,name in enumerate(names):
        complete = np.isfinite(corners[:,j,0]).all(axis=(1,2,3))
        ids = np.flatnonzero(complete)
        assert len(ids)>=5
        pts = corners[ids,j,0].reshape(-1,88,2)
        rms,K,D,rs,ts = cv2.calibrateCamera([obj.copy() for _ in ids],[c[:,None].copy() for c in pts],(w,h),k0.copy(),np.zeros(5),flags=flags)
        case = {'central_frames':(ids+1).tolist(), 'central_rms_px':rms,'camera_matrix':K.tolist(),'distortion':D.ravel().tolist(),
                'complete_grids':int(np.isfinite(corners[:,j]).all(axis=(2,3,4)).sum()),'requested_grids':len(files)*13,'models':{}}
        for mode, km, dm in [('fitted',K,D),('nominal_fixed',k0,np.zeros(5))]:
            xyz = []
            for c in pts:
                ok,r,t = cv2.solvePnP(obj,c,km,dm)
                assert ok
                R,_ = cv2.Rodrigues(r)
                q = obj@R.T+t.ravel(); assert (q[:,2]>0).all()
                xyz.append(q)
            z = np.array([q[:,2].mean()/1000 for q in xyz])
            model = {'board_center_z_m':z.tolist(),'fits':{}}
            for radius in [1,2,3]:
                for axis, comp in [('horizontal',0),('vertical',1)]:
                    ends = [(0,-radius),(0,radius)] if comp==0 else [(-radius,0),(radius,0)]
                    a,b = [offsets.index(e) for e in ends]
                    delta = (corners[ids,j,b]-corners[ids,j,a]).reshape(-1,88,2)
                    fit = depth_fit(delta,xyz)
                    good = np.isfinite(delta).all(axis=(1,2))
                    fit['source_frame_indices']=(ids[good]+1).tolist()
                    if good.sum()>=5:
                        med = np.median(delta[good,:,comp],axis=1)
                        fit['frame_median_r_squared']=float(np.corrcoef(1/z[good],med)[0,1]**2)
                        theory = float(km[0,0]*(2*radius*25*2.74/27)/1000)
                        fit['theory_abs_slope_px_m']=theory
                        fit['measured_theory_fraction']=abs(fit['inverse_depth_slope_xy_px_m'][comp])/theory
                        fit['loo_improvement_percent']=100*(1-fit['leave_one_board_out_vector_rms_px']/fit['leave_one_board_out_constant_shift_rms_px'])
                        angles=np.arange(-radius,radius+1)
                        selected=[offsets.index((0,int(a)) if comp==0 else (int(a),0)) for a in angles]
                        positions=corners[ids,j][:,selected].reshape(len(ids),len(selected),88,2)
                        valid=np.isfinite(positions).all(axis=(1,2,3))
                        changes=positions[valid]-corners[ids[valid],j,0].reshape(-1,1,88,2)
                        gradient=np.einsum('v,fvpc->fpc',angles,changes)/(angles@angles)
                        residual=changes-angles[None,:,None,None]*gradient[:,None]
                        angular_rms=np.sqrt(np.mean(np.sum(residual**2,axis=-1),axis=1))
                        fit['angular_linearity_rms_p50_p95_px']=np.percentile(angular_rms,[50,95]).tolist()
                        # Check whether field-position nuisance terms explain the inverse-depth slope.
                        invz=1000/np.stack(xyz)[good,:,2]
                        field=pts[good].reshape(-1,2)/[w,h]-.5
                        design=np.c_[np.ones(invz.size),invz.ravel(),field]
                        nuisance=np.linalg.lstsq(design,delta[good].reshape(-1,2),rcond=None)[0]
                        fit['with_linear_field_nuisance_slope_xy_px_m']=nuisance[1].tolist()
                        if mode=='fitted' and radius<=2:
                            ax=axes[comp,radius-1]; color=['#dc2626','#2563eb','#15803d'][j]
                            q=np.linspace((1/z[good]).min(),(1/z[good]).max(),100)
                            intercept=fit['intercept_xy_px'][comp]; slope=fit['inverse_depth_slope_xy_px_m'][comp]
                            ax.scatter(1/z[good],med,s=20,color=color,label=f'{name}: b={slope:.2f}, R2={fit["frame_median_r_squared"]:.3f}')
                            ax.plot(q,intercept+slope*q,color=color)
                            if j==0:
                                q0=np.median(1/z[good]); ax.plot(q,intercept+slope*q0-theory*(q-q0),'k--',label='Nominal theory (constant aligned only)')
                            ax.set(xlabel='Central PnP inverse distance (1/m)',ylabel='Endpoint displacement (view px)',title=f'{axis} +/-{radius}')
                            ax.grid(alpha=.2); ax.legend(fontsize=7)
                    model['fits'][f'{axis}_pm{radius}']=fit
            case['models'][mode]=model
        result['cases'][name]=case
        fitted_z=case['models']['fitted']['board_center_z_m']
        print(json.dumps({'case':name,'rms':rms,'f':float(K[0,0]),'fitted_z_range_m':[min(fitted_z),max(fitted_z)]}),flush=True)
    fig.suptitle(f'{args.root.name}: measured vs nominal disparity')
    fig.savefig(out/'theory_comparison.png',dpi=160)
    plt.close(fig)
    dump(out/'disparity_analysis.json',result)


if __name__=='__main__':
    main()
