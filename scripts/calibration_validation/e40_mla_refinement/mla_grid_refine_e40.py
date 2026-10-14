"""E40 White-only rectilinear Fourier grid candidate; native YX0 identity.

Inspired by Schambach/Puente Leon (2020), adapted to a rectangular MLA.
This estimates a periodic image grid, not independently known optical axes.
No scene, checkerboard, SL depth, or saved free-local centers enter fitting.
"""
from __future__ import annotations

from configs.contracts import resolve_runtime_path

from configs.contracts import RUNS_ROOT

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Small deterministic BLAS workloads; avoid an oversized shared thread pool.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import tifffile
from scipy.optimize import minimize
from scipy.ndimage import map_coordinates

REPO = Path(__file__).resolve().parents[3]
from configs.contracts import load_config

OUT = RUNS_ROOT / 'calibration/20261010_mla_refinement_e40/grid'
DATASETS = ["20251222", "20260319", "20260524", "20260526", "20260526_2"]
NAME = "fourier_global_current"
PROTOCOL = dict(
    source="White response slope only; no free-local centers, checker/scene/depth fitting",
    geometry="rectangular affine grid: two independent reciprocal vectors; same saved cell indices",
    periodicity="continuous Fourier magnitude peaks at harmonics1..4, weighted through-origin harmonic fit",
    compression="per ROI 1st..99th percentile contrast; lower threshold 5% of range; gamma0.35",
    window="separable Gaussian sigma=ROI/6 times Hann; bounded3072 native raw px ROI to separate near-9px sampling aliases",
    offset="central768px Gaussian/Hann weighted fundamental Fourier phase; nearest actual integer saved-cell identity branch",
    coordinate_order="full grid YX0 native raw pixels; no image resize, no flip, no reordered indices",
    reference="https://publikationen.bibliothek.kit.edu/1000121019/107227415",
    adaptation="literature-inspired rectangular implementation; not original hexagonal algorithm reproduction",
    qualification="numerical finite grid; diagnostic disagreement is reported, not scene-selected",
    limitations="periodic-image phase center may retain common pupil/photometric bias; optical truth unobserved",
)


def write_json(path, value):
    def encode(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, (np.integer, np.floating, np.bool_)): return x.item()
        if isinstance(x, Path): return str(x.resolve())
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(value, indent=2, default=encode, allow_nan=False), encoding="utf8")


def stats(x):
    x = np.asarray(x, float).ravel()
    x = x[np.isfinite(x)]
    return dict(n=len(x), median=float(np.median(x)), p95=float(np.quantile(x,.95)),
                rms=float(np.sqrt(np.mean(x*x))), max=float(np.max(x))) if len(x) else dict(n=0)


def affine_of_grid(ideal):
    # Saved affine grid establishes only identity and the local spectral search.
    h,w = ideal.shape[:2]
    rows=np.linspace(0,h-1,17).round().astype(int)
    cols=np.linspace(0,w-1,19).round().astype(int)
    yy,xx=np.meshgrid(rows,cols,indexing="ij")
    # The Fourier phase branch must be tied to an actual lenslet, not the
    # midpoint between four lenslets when either grid dimension is even.
    center=np.array([(w-1)//2,(h-1)//2])
    design=np.stack([np.ones_like(xx),xx-center[0],yy-center[1]],-1).reshape(-1,3)
    coeff=np.linalg.lstsq(design,ideal[yy,xx,::-1].reshape(-1,2),rcond=None)[0]
    basis=coeff[1:].T  # XY = origin + basis @ [col-center_col,row-center_row]
    return coeff[0],basis,center


def crop_roi(image, center_xy, size):
    h,w=image.shape
    size=int(min(size,h,w))
    if size%2: size-=1
    left=int(np.clip(round(center_xy[0])-size//2,0,w-size))
    top=int(np.clip(round(center_xy[1])-size//2,0,h-size))
    return np.asarray(image[top:top+size,left:left+size],np.float64),np.array([left,top],float)


def prepare_roi(patch,gamma=.35):
    h,w=patch.shape
    lo,hi=np.nanquantile(patch,[.01,.99])
    floor=lo+.05*(hi-lo)
    raw=np.power(np.clip((patch-floor)/max(hi-floor,1e-12),0,1),gamma)
    x=np.arange(w)-(w-1)/2
    y=np.arange(h)-(h-1)/2
    wx=np.exp(-.5*(x/(w/6))**2)*np.hanning(w)
    wy=np.exp(-.5*(y/(h/6))**2)*np.hanning(h)
    image=np.ascontiguousarray(raw*wy[:,None]*wx[None,:])
    return image,x,y,dict(lo=float(lo),hi=float(hi),floor=float(floor),gamma=gamma)


def dft_value(image,x,y,freq,gradient=False):
    ex=np.exp(-2j*np.pi*x*freq[0]); ey=np.exp(-2j*np.pi*y*freq[1])
    columns=np.column_stack([ex.real,ex.imag])
    if gradient:
        dx=ex*(-2j*np.pi*x)
        columns=np.column_stack([columns,dx.real,dx.imag])
    projected=image@columns
    z=ey@(projected[:,0]+1j*projected[:,1])
    if not gradient: return z
    zx=ey@(projected[:,2]+1j*projected[:,3])
    zy=(ey*(-2j*np.pi*y))@(projected[:,0]+1j*projected[:,1])
    return z,np.array([zx,zy])


def fit_peak(image,x,y,seed):
    scale=max(image.shape)
    seed=np.asarray(seed,float)
    norm=max(float(np.sum(abs(image))),1e-12)
    def objective(k):
        freq=seed+k/scale
        z,dz=dft_value(image,x,y,freq,True)
        power=max(abs(z)**2,1e-30)
        loss=-np.log(power/norm**2)
        grad=-2*np.real(np.conj(z)*dz)/power/scale
        return float(loss),grad
    result=minimize(objective,np.zeros(2),jac=True,method="L-BFGS-B",
                    bounds=[(-.6,.6),(-.6,.6)],
                    options=dict(ftol=1e-13,gtol=1e-10,maxiter=25,maxls=20))
    frequency=seed+result.x/scale
    z=dft_value(image,x,y,frequency)
    return dict(frequency=frequency,amplitude=float(abs(z)/norm),
                phase=float(np.angle(z)),iterations=int(result.nit),
                success=bool(result.success),bound=bool(np.max(abs(result.x))>.595),
                gradient_norm=float(np.linalg.norm(result.jac)))


def estimate_frequencies(patch,seed_basis,gamma=.35):
    image,x,y,preproc=prepare_roi(patch,gamma)
    reciprocal=np.linalg.inv(seed_basis)
    peaks=[]; fitted=[]
    for axis in range(2):
        for harmonic in range(1,5):
            peak=fit_peak(image,x,y,reciprocal[axis]*harmonic)
            peak.update(axis=axis,harmonic=harmonic)
            peaks.append(peak)
        selected=peaks[-4:]
        # All fixed harmonics retained. Magnitude weights suppress nearly absent
        # pupil harmonics without selecting on any downstream scene outcome.
        weights=np.array([p['amplitude']**2 for p in selected])
        harmonics=np.arange(1,5)
        freq=np.array([p['frequency'] for p in selected])
        fitted.append(np.sum(weights[:,None]*harmonics[:,None]*freq,0)/
                      np.sum(weights*harmonics**2))
    reciprocal=np.asarray(fitted)
    basis=np.linalg.inv(reciprocal)
    for peak in peaks:
        peak['harmonic_residual_cycles_per_px']=peak['frequency']-peak['harmonic']*reciprocal[peak['axis']]
    return basis,dict(preprocessing=preproc,reciprocal_xy=reciprocal,peaks=peaks)


def estimate_offset(image,seed_origin,basis,size=768,gamma=.35):
    patch,left_top=crop_roi(image,seed_origin,size)
    weighted,x,y,preproc=prepare_roi(patch,gamma)
    roi_center=left_top+np.array([(patch.shape[1]-1)/2,(patch.shape[0]-1)/2])
    reciprocal=np.linalg.inv(basis)
    phase=np.array([np.angle(dft_value(weighted,x,y,f)) for f in reciprocal])
    predicted_phase=-2*np.pi*(reciprocal@(seed_origin-roi_center))
    wrapped=np.angle(np.exp(1j*(phase-predicted_phase)))
    # Fundamental sign is positive for a centrally bright pupil. Validate this
    # assumption using known symmetric synthetic profiles and record higher
    # harmonics/central template diagnostics; no hidden sign choice from scenes.
    delta=basis@(-wrapped/(2*np.pi))
    return seed_origin+delta,dict(size=size,roi_left_top=left_top,
        phase=phase,predicted_phase=predicted_phase,wrapped_phase_difference=wrapped,
        offset_xy=delta,preprocessing=preproc,
        fundamental_sign_assumption="positive axis fundamental of centrally bright microimage")


def grid_from_parameters(shape,origin,basis,center):
    yy,xx=np.indices(shape[:2],dtype=np.float64)
    xy=origin+np.stack([xx-center[0],yy-center[1]],-1)@basis.T
    return np.asarray(xy[...,::-1],np.float32)


def central_identity_check(image,origin,basis):
    # Spatial-domain check independent of the complex coefficient sign. Fixed
    # actual cell identities and a central pooled template reject half-pitch
    # dark-grid branches without selecting on any scene reconstruction metric.
    rr,cc=np.meshgrid(np.arange(-25,26),np.arange(-25,26),indexing='ij')
    centers=origin+np.stack([cc,rr],-1).reshape(-1,2)@basis.T
    mean_values=[]
    for phase in [(0,0),(.5,0),(0,.5),(.5,.5)]:
        xy=centers+np.asarray(phase)@basis.T
        vals=map_coordinates(image,[xy[:,1],xy[:,0]],order=1,mode='nearest',prefilter=False)
        mean_values.append(float(np.mean(vals)))
    offsets=np.linspace(-4.5,4.5,37)
    template=np.empty((37,37))
    for yi,dy in enumerate(offsets):
        for xi,dx in enumerate(offsets):
            xy=centers+[dx,dy]
            vals=map_coordinates(image,[xy[:,1],xy[:,0]],order=1,mode='nearest',prefilter=False)
            template[yi,xi]=np.mean(vals)
    margin=mean_values[0]-min(mean_values[1:])
    contrast=float(np.max(template)-np.min(template))
    return dict(cells=len(centers),phase00_halfx_halfy_halfxy_mean=mean_values,
        bright_vs_dark_margin=margin,pooled_template_contrast=contrast,
        passed=bool(margin>.1*contrast and mean_values[0]>mean_values[3]),
        offsets_raw_px=offsets,pooled_template=template,
        limitation='rejects half-period dark-cell identity; does not certify optical-ray center')


def synthetic_image(shape,basis,origin,profile="disk",vignette=True):
    yy,xx=np.indices(shape,dtype=float)
    xy=np.stack([xx-origin[0],yy-origin[1]],-1)
    frac=xy@np.linalg.inv(basis).T
    frac-=np.round(frac)
    local=frac@basis.T
    r=np.linalg.norm(local,axis=-1)
    if profile=="disk": signal=1/(1+np.exp((r-3.75)/.45))
    elif profile=="gaussian": signal=np.exp(-.5*(r/2.0)**2)
    else: raise ValueError(profile)
    if vignette:
        xnorm=(xx-shape[1]/2)/(shape[1]/2)
        ynorm=(yy-shape[0]/2)/(shape[0]/2)
        signal*=np.exp(-.5*(xnorm*xnorm+ynorm*ynorm))
        # Slow within-pupil modulation: frequency and phase are separated.
        signal*=1+.12*xnorm*local[...,0]/4+.08*ynorm*local[...,1]/4
    return signal+.03


def synthetic_validation(gammas=(.35,),vignettes=(True,),shape=(768,1024)):
    mid=np.array([(shape[1]-1)/2,(shape[0]-1)/2])
    angle=.0017
    rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    true_basis=rot@np.diag([9.0137,9.0082])
    seed_basis=true_basis@np.diag([1.00008,.99994])
    truth=mid+np.array([.31,-.23]); seed=truth+np.array([.22,-.18])
    rows=[]
    for profile in ["disk","gaussian"]:
      for vignette in vignettes:
       for gamma in gammas:
        image=synthetic_image(shape,true_basis,truth,profile,vignette)
        patch,_=crop_roi(image,mid,min(shape))
        basis,detail=estimate_frequencies(patch,seed_basis,gamma)
        origin,od=estimate_offset(image,seed,basis,gamma=gamma)
        corners=np.array([[0,0],[shape[1]-1,0],[0,shape[0]-1],[shape[1]-1,shape[0]-1]],float)-truth
        grid_error=corners@np.linalg.inv(true_basis).T@(basis-true_basis).T+(origin-truth)
        actual_grid_extrapolation={}
        for dataset in DATASETS:
            saved=np.load(Path(load_config('configs.dataset_'+dataset)['paths']['raw_calib']['asset_dir'])/'mla_centers_ideal.npy',mmap_mode='r')
            gh,gw=saved.shape[:2]
            corners_cell=np.array([[-(gw-1)/2,-(gh-1)/2],[(gw-1)/2,-(gh-1)/2],
                                   [-(gw-1)/2,(gh-1)/2],[(gw-1)/2,(gh-1)/2]])
            error=corners_cell@(basis-true_basis).T+(origin-truth)
            actual_grid_extrapolation[dataset]=dict(shape=list(saved.shape),corner_error_raw_px=stats(np.linalg.norm(error,axis=-1)),
                frequency_only_corner_error_raw_px=stats(np.linalg.norm(corners_cell@(basis-true_basis).T,axis=-1)))
        rows.append(dict(profile=profile,gamma=gamma,vignette=vignette,
            true_basis_xy=true_basis,seed_basis_xy=seed_basis,
            estimated_basis_xy=basis,spacing_matrix_error_px=basis-true_basis,
            origin_error_xy_px=origin-truth,corner_position_error_px=stats(np.linalg.norm(grid_error,axis=-1)),
            actual_grid_extrapolation=actual_grid_extrapolation,spectral=detail,offset=od))
    return dict(protocol="known rect-grid shift/anisotropic pitch/rotation with slow asymmetric vignetting; no scene",cases=rows)


def register(dataset,path,metadata_path):
    index=OUT/"candidate_index.json"
    value=json.loads(index.read_text()) if index.exists() else dict(datasets=[])
    value['datasets']=[v for v in value['datasets'] if v['dataset']!=dataset]
    value['datasets'].append(dict(dataset=dataset,candidates=[dict(name=NAME,
        grid_yx0_path=str(path.resolve()),nan_fill="reject",role="candidate",
        metadata_path=str(metadata_path.resolve()))]))
    value['datasets'].sort(key=lambda v:DATASETS.index(v['dataset']))
    value['protocol']=PROTOCOL
    value['registered_utc']=datetime.now(timezone.utc).isoformat()
    value['reuse']={"20251031":"20251222"}
    write_json(index,value)


def fit_dataset(dataset):
    started=time.perf_counter()
    config=load_config("configs.dataset_"+dataset)
    asset=Path(config['paths']['raw_calib']['asset_dir'])
    slope_path=asset/'slope_map.tif'
    slope=tifffile.memmap(slope_path,mode='r')
    ideal=np.load(asset/'mla_centers_ideal.npy')
    seed_origin,seed_basis,center=affine_of_grid(ideal)
    patch,left_top=crop_roi(slope,seed_origin,3072)
    basis,spectral=estimate_frequencies(patch,seed_basis)
    origin,offset=estimate_offset(slope,seed_origin,basis)
    identity=central_identity_check(slope,origin,basis)
    if not identity['passed']: raise ValueError('central spatial bright-grid identity check failed')
    candidate=grid_from_parameters(ideal.shape,origin,basis,center)
    if not np.isfinite(candidate).all(): raise ValueError('nonfinite candidate')
    path=OUT/f'{dataset}_mla_centers_spectral_v3.npy'
    meta_path=OUT/f'{dataset}_spectral_metadata_v3.json'
    if path.exists(): raise FileExistsError(f'immutable registered candidate already exists: {path}')
    np.save(path,candidate)
    delta=np.linalg.norm(candidate.astype(float)-ideal.astype(float),axis=-1)
    meta=dict(dataset=dataset,candidate_name=NAME,registered_utc=datetime.now(timezone.utc).isoformat(),
        status='registered_before_scene_evaluation',source_slope=slope_path,source_saved_ideal=asset/'mla_centers_ideal.npy',
        grid_yx0_path=path,shape=list(candidate.shape),dtype=str(candidate.dtype),protocol=PROTOCOL,
        seed_origin_xy=seed_origin,seed_basis_xy=seed_basis,estimated_origin_xy=origin,estimated_basis_xy=basis,
        basis_difference_xy_px=basis-seed_basis,central_roi_left_top_xy=left_top,
        grid_difference_to_saved_ideal_raw_px=stats(delta),spectral=spectral,offset=offset,
        central_spatial_identity_check=identity,
        grid_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        registration_seconds=time.perf_counter()-started,
        validation_status='synthetic validated; independent exposure/ROI diagnostics follow without mutating registered grid')
    write_json(meta_path,meta)
    register(dataset,path,meta_path)
    print(json.dumps(dict(dataset=dataset,seconds=meta['registration_seconds'],basis_difference=(basis-seed_basis).tolist(),
        offset=(origin-seed_origin).tolist(),delta=stats(delta),path=str(path)),ensure_ascii=False),flush=True)
    return meta


def read_white(path):
    try: return tifffile.memmap(path,mode='r')
    except ValueError: return tifffile.imread(path)


def diagnostic_fit(image,meta,roi_center,size=3072):
    seed_basis=np.asarray(meta['seed_basis_xy'])
    patch,left_top=crop_roi(image,roi_center,size)
    basis,spectral=estimate_frequencies(patch,seed_basis)
    origin,offset=estimate_offset(image,np.asarray(meta['seed_origin_xy']),basis)
    candidate_basis=np.asarray(meta['estimated_basis_xy'])
    candidate_origin=np.asarray(meta['estimated_origin_xy'])
    gh,gw=meta['shape'][:2]
    corners=np.array([[-(gw-1)/2,-(gh-1)/2],[(gw-1)/2,-(gh-1)/2],
                      [-(gw-1)/2,(gh-1)/2],[(gw-1)/2,(gh-1)/2]])
    delta=corners@(basis-candidate_basis).T+(origin-candidate_origin)
    return dict(roi_left_top_xy=left_top,roi_shape=list(patch.shape),basis_xy=basis,origin_xy=origin,
        basis_delta_vs_candidate_px=basis-candidate_basis,origin_delta_vs_candidate_px=origin-candidate_origin,
        full_grid_corner_delta_vs_candidate_raw_px=stats(np.linalg.norm(delta,axis=-1)),
        spectral=spectral,offset=offset)


def diagnostics_dataset(dataset):
    started=time.perf_counter()
    meta_path=OUT/f'{dataset}_spectral_metadata_v3.json'
    meta=json.loads(meta_path.read_text())
    slope=read_white(meta['source_slope'])
    h,w=slope.shape
    regional=[]
    for label,fx,fy in [('center',.5,.5),('left',.25,.5),('right',.75,.5),('top',.5,.25),('bottom',.5,.75)]:
        result=diagnostic_fit(slope,meta,np.array([fx*(w-1),fy*(h-1)]))
        result['region']=label
        regional.append(result)
    manifest=RUNS_ROOT / 'calibration/20261010_flatfield_lattice_e39/lattice/input_manifest.csv'
    rows=list(csv.DictReader(manifest.open(encoding='utf8')))
    qualification=[]; eligible=[]
    for row in rows:
        if row['dataset']!=dataset: continue
        rec=dict(path=row['path'],exposure=float(row['exposure']),source_status=row['status'])
        if row['status']!='read':
            rec.update(eligible=False,reason='unreadable_source'); qualification.append(rec); continue
        image=read_white(row['path'])
        patch,_=crop_roi(image,np.asarray(meta['seed_origin_xy']),192)
        lo,hi=np.quantile(patch,[.01,.999])
        rec.update(central_p01=float(lo),central_p999=float(hi),central_saturated_fraction=float(np.mean(patch>=250)),
            eligible=bool(hi>15 and hi<240 and hi-lo>3),
            reason='eligible' if hi>15 and hi<240 and hi-lo>3 else 'low_response_or_high_intensity')
        qualification.append(rec)
        if rec['eligible']: eligible.append(rec)
    eligible.sort(key=lambda r:r['exposure'])
    selected=sorted(set(np.rint(np.linspace(0,len(eligible)-1,4)).astype(int))) if eligible else []
    exposures=[]
    for index in selected:
        item=eligible[index]
        image=read_white(item['path'])
        result=diagnostic_fit(image,meta,np.asarray(meta['seed_origin_xy']))
        result.update(path=item['path'],exposure=item['exposure'],selection_index=int(index))
        exposures.append(result)
    exposure_folds=[]
    for fold in range(2):
        train=[r for i,r in enumerate(exposures) if i%2!=fold]
        test=[r for i,r in enumerate(exposures) if i%2==fold]
        if not train or not test: continue
        fitted_basis=np.mean([np.asarray(r['basis_xy']) for r in train],axis=0)
        fitted_origin=np.mean([np.asarray(r['origin_xy']) for r in train],axis=0)
        seed_reciprocal=np.linalg.inv(np.asarray(meta['seed_basis_xy']))
        train_reciprocal=np.linalg.inv(fitted_basis)
        heldout=[]
        for item in test:
            image=read_white(item['path'])
            patch,left_top=crop_roi(image,np.asarray(meta['seed_origin_xy']),3072)
            weighted,x,y,_=prepare_roi(patch)
            seed_power=[];fit_power=[]
            for axis in range(2):
                for harmonic in range(1,5):
                    seed_power.append(abs(dft_value(weighted,x,y,seed_reciprocal[axis]*harmonic))**2)
                    fit_power.append(abs(dft_value(weighted,x,y,train_reciprocal[axis]*harmonic))**2)
            coherence=float(np.sum(fit_power)/np.sum(seed_power))
            observed_origin,_=estimate_offset(image,np.asarray(meta['seed_origin_xy']),fitted_basis)
            heldout.append(dict(exposure=item['exposure'],coherence_power_ratio_vs_saved_ideal=coherence,
                central_phase_origin_delta_vs_train_raw_px=observed_origin-fitted_origin,
                central_phase_origin_distance_vs_train_raw_px=float(np.linalg.norm(observed_origin-fitted_origin))))
        exposure_folds.append(dict(fold=fold,train_exposures=[r['exposure'] for r in train],
            test_exposures=[r['exposure'] for r in test],train_basis_xy=fitted_basis,train_origin_xy=fitted_origin,
            heldout=heldout,metric='White harmonic coherence and image phase repeatability, not optical-center truth'))
    np.savez_compressed(OUT/f'{dataset}_central_template.npz',
        offsets_raw_px=np.asarray(meta['central_spatial_identity_check']['offsets_raw_px']),
        pooled_template=np.asarray(meta['central_spatial_identity_check']['pooled_template']))
    diagnostic=dict(dataset=dataset,candidate_path=meta['grid_yx0_path'],protocol=PROTOCOL,
        regional_fits=regional,exposure_qualification=qualification,selected_exposure_fits=exposures,
        exposure_independent_twofold=exposure_folds,
        counts=dict(source_rows=len(qualification),eligible=len(eligible),selected=len(exposures)),
        leakage='candidate uses production White slope across exposures; these are sensitivity/re-estimation checks, not held-out performance claims',
        minutes=(time.perf_counter()-started)/60)
    write_json(OUT/f'{dataset}_white_diagnostics.json',diagnostic)
    meta['validation_status']='complete White-only sensitivity checks; grid remains immutable'
    meta['diagnostic_path']=str((OUT/f'{dataset}_white_diagnostics.json').resolve())
    write_json(meta_path,meta)
    print(json.dumps(dict(diagnostics=dataset,counts=diagnostic['counts'],minutes=diagnostic['minutes'],
        exposure_fullgrid_corner_delta=[r['full_grid_corner_delta_vs_candidate_raw_px']['max'] for r in exposures],
        region_fullgrid_corner_delta=[r['full_grid_corner_delta_vs_candidate_raw_px']['max'] for r in regional])),flush=True)
    return diagnostic


def invalidate_prototypes():
    for path in sorted(OUT.glob('*spectral_metadata*.json')):
        if path.name.endswith('_v3.json'): continue
        meta=json.loads(path.read_text())
        meta['status']='invalid_prototype_not_for_scene_evaluation'
        meta['withdrawal_reason']='v1 used half-cell geometric midpoint as phase identity; v2 fixed identity but1536px spectral ROI did not sufficiently resolve near-9px sampling aliases'
        write_json(path,meta)


def make_summary():
    diagnostic=[]
    for dataset in DATASETS:
        path=OUT/f'{dataset}_white_diagnostics.json'
        if path.exists(): diagnostic.append(json.loads(path.read_text()))
    validation=json.loads((OUT/'synthetic_validation.json').read_text())
    write_json(OUT/'summary.json',dict(protocol=PROTOCOL,datasets=diagnostic,synthetic=validation,
        candidate_index_path=str((OUT/'candidate_index.json').resolve()),
        scene_status='independent parent evaluation; no scene result used to choose candidate parameters'))
    region_rows=[];exposure_rows=[];candidate_rows=[];fold_rows=[]
    for ds in diagnostic:
        name=ds['dataset']; meta=json.loads((OUT/f'{name}_spectral_metadata_v3.json').read_text())
        b=np.asarray(meta['estimated_basis_xy']); oldb=np.asarray(meta['seed_basis_xy'])
        shift=np.asarray(meta['estimated_origin_xy'])-np.asarray(meta['seed_origin_xy'])
        candidate_rows.append(dict(dataset=name,grid_rows=meta['shape'][0],grid_cols=meta['shape'][1],
            col_pitch_raw_px=float(np.linalg.norm(b[:,0])),row_pitch_raw_px=float(np.linalg.norm(b[:,1])),
            col_pitch_delta_raw_px=float(np.linalg.norm(b[:,0])-np.linalg.norm(oldb[:,0])),
            row_pitch_delta_raw_px=float(np.linalg.norm(b[:,1])-np.linalg.norm(oldb[:,1])),
            center_shift_x_raw_px=shift[0],center_shift_y_raw_px=shift[1],
            fullgrid_delta_median_raw_px=meta['grid_difference_to_saved_ideal_raw_px']['median'],
            fullgrid_delta_max_raw_px=meta['grid_difference_to_saved_ideal_raw_px']['max']))
        for label,key,target in [('region','regional_fits',region_rows),('exposure','selected_exposure_fits',exposure_rows)]:
            for r in ds[key]:
                delta=np.asarray(r['basis_delta_vs_candidate_px']); off=np.asarray(r['origin_delta_vs_candidate_px'])
                target.append(dict(dataset=name,name=r.get('region',r.get('exposure')),basis_dxx=delta[0,0],
                    basis_dxy=delta[0,1],basis_dyx=delta[1,0],basis_dyy=delta[1,1],
                    origin_dx_raw_px=off[0],origin_dy_raw_px=off[1],
                    fullgrid_corner_delta_max_raw_px=r['full_grid_corner_delta_vs_candidate_raw_px']['max']))
        for fold in ds['exposure_independent_twofold']:
            for row in fold['heldout']:
                fold_rows.append(dict(dataset=name,fold=fold['fold'],exposure=row['exposure'],
                    coherence_power_ratio_vs_saved_ideal=row['coherence_power_ratio_vs_saved_ideal'],
                    central_phase_origin_distance_vs_train_raw_px=row['central_phase_origin_distance_vs_train_raw_px']))
    for filename,rows in [('candidate_summary.csv',candidate_rows),('regional_diagnostics.csv',region_rows),
                           ('exposure_diagnostics.csv',exposure_rows),('exposure_twofold.csv',fold_rows)]:
        with (OUT/filename).open('w',newline='',encoding='utf8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    for ax,ds in zip(axes.ravel(),diagnostic):
        name=ds['dataset']; meta=json.loads((OUT/f'{name}_spectral_metadata_v3.json').read_text())
        path=Path(meta['source_saved_ideal']); ideal=np.load(path,mmap_mode='r')
        proposed=np.load(resolve_runtime_path(meta['grid_yx0_path']),mmap_mode='r')
        yy,xx=np.meshgrid(np.linspace(2,ideal.shape[0]-3,9).round().astype(int),
                          np.linspace(2,ideal.shape[1]-3,11).round().astype(int),indexing='ij')
        d=proposed[yy,xx].astype(float)-ideal[yy,xx].astype(float)
        ax.quiver(xx/(ideal.shape[1]-1),yy/(ideal.shape[0]-1),d[...,1],d[...,0],
                  angles='xy',scale_units='xy',scale=1.5,color='#1764a1')
        ax.set_title(name+f"  median {meta['grid_difference_to_saved_ideal_raw_px']['median']:.3f} raw px")
        ax.set_xlim(0,1);ax.set_ylim(1,0)
        ax.set_xlabel('normalized unchanged column identity');ax.set_ylabel('normalized row')
    axes.ravel()[-1].axis('off')
    axes.ravel()[-1].text(.05,.5,'Candidate minus saved ideal\n1 panel-width arrow = 1.5 raw px\nRaw native pixel displacement\nNo scene/SL fitting',va='center')
    fig.tight_layout();fig.savefig(OUT/'candidate_displacement.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for idx,ds in enumerate(diagnostic):
        ex=[r['full_grid_corner_delta_vs_candidate_raw_px']['max'] for r in ds['selected_exposure_fits']]
        reg=[r['full_grid_corner_delta_vs_candidate_raw_px']['max'] for r in ds['regional_fits'][1:]]
        axes[0].scatter(np.full(len(ex),idx)-.1,ex,color='#1764a1')
        axes[0].scatter(np.full(len(reg),idx)+.1,reg,color='#b45112',marker='x')
        ratios=[r['coherence_power_ratio_vs_saved_ideal'] for fold in ds['exposure_independent_twofold'] for r in fold['heldout']]
        axes[1].scatter(np.full(len(ratios),idx),ratios)
    axes[0].set_title('Re-estimation sensitivity; full-grid corner extrapolation')
    axes[0].set_ylabel('max native raw-pixel difference')
    axes[0].scatter([],[],label='independent exposures',color='#1764a1');axes[0].scatter([],[],label='off-center ROIs',marker='x',color='#b45112');axes[0].legend()
    axes[1].set_title('Exposure-held-out Fourier power / saved-ideal power')
    axes[1].axhline(1,color='gray',ls='--');axes[1].set_ylabel('coherence power ratio; not geometric accuracy')
    for ax in axes:
        ax.set_xticks(range(len(diagnostic)),[d['dataset'].replace('2026','').replace('2025','') for d in diagnostic]);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'white_frequency_diagnostics.png',dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--datasets',nargs='+',default=DATASETS)
    parser.add_argument('--synthetic-only',action='store_true')
    parser.add_argument('--diagnostics',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.diagnostics:
        invalidate_prototypes()
        for dataset in args.datasets: diagnostics_dataset(dataset)
        make_summary()
        return
    validation=synthetic_validation((.35,),(False,True),(2304,3072))
    write_json(OUT/'synthetic_validation.json',validation)
    print(json.dumps(dict(synthetic=[dict(profile=v['profile'],origin_error=v['origin_error_xy_px'].tolist(),
        corner_error=v['corner_position_error_px']) for v in validation['cases']])),flush=True)
    if not args.synthetic_only:
        for dataset in args.datasets: fit_dataset(dataset)


if __name__=='__main__': main()
