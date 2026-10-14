"""E39 fixed-cell White-exposure lattice repeatability, source read-only.

This compares image-defined proxy centers, not true microlens optical axes.
Saved ideal-grid indices establish cell identity. Exposure intensity is never
renormalized before the fixed DN qualification. All samples/failures are kept.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import tifffile
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[3]
from configs.contracts import load_config
from algorithms.raw_calib.mla_calibration import fit_circle_algebraic

OUT = RUNS_ROOT / 'calibration/20261010_flatfield_lattice_e39/lattice'
DATASETS = ["20251222", "20260319", "20260524", "20260526", "20260526_2"]
METHODS = ["circle11", "paraboloid7"]
PROTOCOL = dict(
    identity="31x41 fixed saved-ideal grid indices; no exposure-dependent cell detection or reassignment",
    coordinates="raw sensor native XY0 pixels, saved arrays originally YX0",
    exposure="numeric TIFF filename is inherited nominal exposure label, not an independently measured shutter",
    input="retained averaged White TIFF raw DN; no exposure/intensity renormalization",
    qualification="finite patch, peak>10 DN, contrast>=2 DN, no patch pixel>=250 DN",
    circle="production algebraic gradient-weighted circle on fixed 11x11 patch, initial integer=round(saved ideal)",
    paraboloid="production quadratic vertex/negative Hessian/relative RMS<=0.15 on fixed7x7 patch",
    bounds="estimated displacement<=0.45 mean MLA pitch; algebraic circle radius0.5..8px",
    masks="method/exposure qualification recorded; all candidate geometries share exactly the same per-exposure evaluation cell mask",
    split="sorted numeric exposure labels index modulo2; each local training mean requires>=2 qualified exposures per cell",
    models="saved ideal, saved local, train-fold global affine, train-fold per-cell local mean, affine+3x4 bilinear residual with fixed smooth penalty",
    field="training affine gauge removed from smooth local field and transferred to global affine; predictions invariant",
    metric="distance to held-out image proxy centers, not optical-center truth or scene depth",
    limitations="averaged exposure images are independent exposure levels, not repeated frames at fixed exposure; static shared estimator bias remains invisible",
)


def write_json(path, value):
    def encode(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.integer, np.floating, np.bool_)):
            return x.item()
        if isinstance(x, Path):
            return str(x)
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(value, indent=2, default=encode, allow_nan=False), encoding="utf-8")


def q(values):
    values = np.asarray(values).ravel()
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(n=0, mean=None, median=None, p05=None, p95=None, rms=None)
    return dict(n=len(values), mean=float(np.mean(values)), median=float(np.median(values)),
                p05=float(np.quantile(values, .05)), p95=float(np.quantile(values, .95)),
                rms=float(np.sqrt(np.mean(values**2))))


def read_image(path):
    try:
        return tifffile.memmap(path, mode="r")
    except ValueError:
        return tifffile.imread(path)


def sample_grid(ideal, rows=31, cols=41):
    gh, gw = ideal.shape[:2]
    iy = np.rint(np.linspace(3, gh-4, rows)).astype(int)
    ix = np.rint(np.linspace(3, gw-4, cols)).astype(int)
    rr, cc = np.meshgrid(iy, ix, indexing="ij")
    yx = np.asarray(ideal[rr, cc], float).reshape(-1, 2)
    cell = np.stack([rr.ravel(), cc.ravel()], -1)
    normalized = np.stack([2*cell[:, 1]/(gw-1)-1, 2*cell[:, 0]/(gh-1)-1], -1)
    regions = np.full(len(cell), "other", dtype="U10")
    nx, ny = (normalized+1).T/2
    regions[(nx>.4)&(nx<.6)&(ny>.4)&(ny<.6)] = "center"
    for name, xs, ys in [("TL", nx<.2, ny<.2), ("TR", nx>.8, ny<.2),
                         ("BL", nx<.2, ny>.8), ("BR", nx>.8, ny>.8)]:
        regions[xs&ys] = name
    return yx[:, ::-1].copy(), cell, normalized, regions


def extract_patches(image, xy, radius):
    integer = np.rint(xy).astype(int)
    size = 2*radius+1
    patches = np.full((len(xy), size, size), np.nan, dtype=np.float32)
    h, w = image.shape
    ok = np.isfinite(xy).all(-1) & (integer[:, 0]-radius>=0) & (integer[:, 0]+radius<w) \
        & (integer[:, 1]-radius>=0) & (integer[:, 1]+radius<h)
    dy, dx = np.mgrid[-radius:radius+1, -radius:radius+1]
    patches[ok] = image[integer[ok, 1, None, None]+dy, integer[ok, 0, None, None]+dx]
    return patches, integer, ok


def fit_patches(patches, integer_xy, ideal_xy, pitch, method):
    n, size, _ = patches.shape
    radius = size//2
    finite = np.isfinite(patches).all((1, 2))
    clean = np.where(np.isfinite(patches), patches, 0)
    peak, floor = clean.max((1, 2)), clean.min((1, 2))
    contrast = peak-floor
    low = peak<=10
    saturated = np.any(clean>=250, axis=(1, 2))
    flat = contrast<2
    eligible = finite & ~low & ~saturated & ~flat
    center = np.full((n, 2), np.nan)
    numerical = np.zeros(n, bool)
    fit_rmse = np.full(n, np.nan)
    fit_radius = np.full(n, np.nan)
    if method == "circle11":
        for j in np.flatnonzero(eligible):
            cx, cy, fitted_r, success = fit_circle_algebraic(clean[j])
            center[j] = integer_xy[j]-radius+[cx, cy]
            numerical[j] = success and np.isfinite([cx, cy, fitted_r]).all() and .5<fitted_r<8
            fit_radius[j] = fitted_r
    elif method == "paraboloid7":
        yy, xx = np.mgrid[-radius:radius+1, -radius:radius+1]
        design = np.stack([xx**2, yy**2, xx*yy, xx, yy, np.ones_like(xx)], -1).reshape(-1, 6)
        coeff = clean.reshape(n, -1)@np.linalg.pinv(design).T
        a, b, c, d, e, _ = coeff.T
        determinant = 4*a*b-c**2
        with np.errstate(divide="ignore", invalid="ignore"):
            cx=(c*e-2*b*d)/determinant
            cy=(c*d-2*a*e)/determinant
        center = integer_xy+np.stack([cx, cy], -1)
        fit_rmse=np.sqrt(np.mean((clean.reshape(n, -1)-coeff@design.T)**2, axis=1))/np.maximum(contrast, 1e-6)
        numerical=(a<0)&(b<0)&(determinant>0)&(abs(cx)<=radius+1.5)&(abs(cy)<=radius+1.5)&(fit_rmse<=.15)
    else:
        raise ValueError(method)
    shift = np.linalg.norm(center-ideal_xy, axis=-1)
    bounds = np.isfinite(center).all(-1)&(shift<=.45*pitch)
    valid = eligible & numerical & bounds
    center[~valid] = np.nan
    reason=np.full(n, "valid", dtype="U24")
    reason[~bounds]="center_bound"
    reason[~numerical]="fit_shape_failure"
    reason[flat]="low_contrast"
    reason[saturated]="saturated"
    reason[low]="low_peak"
    reason[~finite]="invalid_or_boundary"
    # Image-shape asymmetry is a proxy relative to the fixed ideal patch,
    # not a calibrated pupil asymmetry or an independent optical-axis estimate.
    asymmetry=np.mean(abs(clean-clean[:, ::-1, ::-1]), axis=(1, 2))/np.maximum(contrast, 1e-6)
    yy, xx=np.mgrid[-radius:radius+1, -radius:radius+1]
    directional_x=np.mean(clean*xx, (1, 2))/np.maximum(contrast, 1e-6)
    directional_y=np.mean(clean*yy, (1, 2))/np.maximum(contrast, 1e-6)
    return dict(center=center, valid=valid, reason=reason, peak=peak, contrast=contrast,
                saturated_fraction=np.mean(clean>=250, axis=(1, 2)), fit_rmse=fit_rmse,
                circle_radius=fit_radius, asymmetry=asymmetry,
                directional_x=directional_x, directional_y=directional_y)


def affine_fit(xy, displacement, mask):
    design=np.column_stack([np.ones(len(xy)), xy])
    coeff=np.linalg.lstsq(design[mask], displacement[mask], rcond=None)[0]
    return design@coeff, coeff


def bilinear_basis(normalized_xy, grid_hw=(3, 4)):
    ny, nx=grid_hw
    xy=(normalized_xy+1)/2*np.array([nx-1, ny-1])
    xy=np.clip(xy, [0, 0], [nx-1-1e-9, ny-1-1e-9])
    ix, iy=np.floor(xy).astype(int).T
    fx, fy=(xy-np.floor(xy)).T
    result=np.zeros((len(xy), ny*nx))
    for dx, dy, weight in [(0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),(0,1,(1-fx)*fy),(1,1,fx*fy)]:
        result[np.arange(len(xy)), (iy+dy)*nx+ix+dx]=weight
    return result


def fit_models(ideal, normalized, means, trained):
    delta=means-ideal
    affine, coeff=affine_fit(normalized, delta, trained)
    basis=bilinear_basis(normalized)
    ny, nx=3, 4
    edges=[]
    for y in range(ny):
        for x in range(nx):
            for dy, dx in [(1,0),(0,1)]:
                if y+dy<ny and x+dx<nx:
                    row=np.zeros(ny*nx); row[y*nx+x]=1; row[(y+dy)*nx+x+dx]=-1
                    edges.append(row)
    smooth=np.asarray(edges)
    # Fixed scale: data mean squared plus .01*mean neighbor difference squared.
    design=np.vstack([basis[trained]/np.sqrt(trained.sum()), np.sqrt(.01/len(smooth))*smooth])
    target=np.vstack([(delta-affine)[trained]/np.sqrt(trained.sum()), np.zeros((len(smooth),2))])
    nodes=np.linalg.lstsq(design,target,rcond=None)[0]
    local=basis@nodes
    gauge,gauge_coeff=affine_fit(normalized,local,trained)
    constrained=affine+local
    canonical_affine=affine+gauge
    canonical_local=local-gauge
    assert np.max(abs(constrained-canonical_affine-canonical_local))<1e-9
    return dict(ideal=ideal, affine=ideal+affine, local_mean=means,
                constrained_local=ideal+constrained), dict(
                    affine_coeff_normalized_xy=coeff,
                    constrained_affine_coeff_normalized_xy=coeff+gauge_coeff,
                    constrained_nodes_xy=nodes,
                    constrained_local_rms_px=float(np.sqrt(np.mean(np.sum(canonical_local[trained]**2,axis=1)))),
                    gauge_prediction_max_difference_px=float(np.max(abs(constrained-canonical_affine-canonical_local))))


def safe_corr(x, y):
    x,y=np.asarray(x).ravel(),np.asarray(y).ravel()
    ok=np.isfinite(x)&np.isfinite(y)
    if ok.sum()<8 or np.std(x[ok])<1e-10 or np.std(y[ok])<1e-10:
        return None
    return float(np.corrcoef(x[ok],y[ok])[0,1])


def summarize_dataset(name, ideal, saved_local, normalized, regions, exposures, results, out):
    output_rows, fold_rows, summaries=[],[],[]
    for method, result in results.items():
        centers=np.stack([r["center"] for r in result])
        valid=np.stack([r["valid"] for r in result])
        contrast=np.stack([r["contrast"] for r in result])
        peaks=np.stack([r["peak"] for r in result])
        # Both fold predictions qualify each identity using only their own train
        # observations. The common qualification intersection is reported and is
        # used for paired geometry comparison, not test error based selection.
        fold_predictions=[]; fold_infos=[]; fold_means=[]; fold_trained=[]
        for fold in range(2):
            train=np.arange(len(exposures))%2!=fold
            count=valid[train].sum(0)
            means=np.nansum(centers[train],axis=0)/np.maximum(count[:,None],1)
            trained=(count>=2)&np.isfinite(ideal).all(-1)
            if trained.sum()<20:
                fold_predictions.append(None); fold_infos.append(dict(fold=fold,status="insufficient_train_cells",n=int(trained.sum())))
            else:
                prediction,info=fit_models(ideal,normalized,means,trained)
                prediction["saved_local"]=saved_local
                fold_predictions.append(prediction); fold_infos.append(dict(fold=fold,status="completed",trained_cells=int(trained.sum()),**info))
            fold_means.append(means); fold_trained.append(trained)
        stable=fold_trained[0]&fold_trained[1]&np.isfinite(saved_local).all(-1)
        for fold in range(2):
            prediction=fold_predictions[fold]
            if prediction is None:
                continue
            for ei in np.flatnonzero(np.arange(len(exposures))%2==fold):
                common=stable&valid[ei]
                for model,xy in prediction.items():
                    error=np.linalg.norm(xy-centers[ei],axis=1)
                    for region in ["all","center","TL","TR","BL","BR"]:
                        mask=common if region=="all" else common&(regions==region)
                        s=q(error[mask])
                        row=dict(dataset=name,method=method,fold=fold,exposure=exposures[ei],
                                 model=model,region=region,requested_cells=len(ideal),stable_cells=int(stable.sum()),
                                 valid_test_cells=int(valid[ei].sum()),evaluation_cells=int(mask.sum()),
                                 mae_px=s["mean"],median_px=s["median"],p95_px=s["p95"],rms_px=s["rms"])
                        output_rows.append(row)
        if stable.sum()>=20 and all(p is not None for p in fold_predictions):
            displacement0=fold_means[0]-ideal
            displacement1=fold_means[1]-ideal
            aff0,_=affine_fit(normalized,displacement0,stable)
            aff1,_=affine_fit(normalized,displacement1,stable)
            raw_repeat=np.linalg.norm(displacement0-displacement1,axis=1)
            local0,local1=displacement0-aff0,displacement1-aff1
            repeat=np.linalg.norm(local0-local1,axis=1)
            noise_estimate=q(repeat[stable])["rms"]/np.sqrt(2)
            static0=(local0+local1)/2
            cell_slopes=np.full((len(ideal),2),np.nan)
            for j in np.flatnonzero(stable):
                use=valid[:,j]
                if use.sum()>=5 and np.ptp(peaks[use,j])>=30:
                    x=(peaks[use,j]-peaks[use,j].mean())/100
                    design=np.column_stack([np.ones(use.sum()),x])
                    cell_slopes[j]=np.linalg.lstsq(design,centers[use,j]-ideal[j],rcond=None)[0][1]
            model_summary={}
            for model in fold_predictions[0]:
                rows=[r for r in output_rows if r["method"]==method and r["model"]==model and r["region"]=="all" and r["evaluation_cells"]]
                model_summary[model]=dict(exposures_scored=len(rows),
                                         mean_exposure_mae_px=float(np.mean([r["mae_px"] for r in rows])),
                                         mean_exposure_rms_px=float(np.mean([r["rms_px"] for r in rows])))
            summaries.append(dict(method=method,status="completed",requested_cells=len(ideal),stable_cells=int(stable.sum()),
                                  paired_raw_repeatability_px=q(raw_repeat[stable]),
                                  paired_after_affine_repeatability_px=q(repeat[stable]),
                                  static_local_norm_px=q(np.linalg.norm(static0[stable],axis=1)),
                                  signed_local_split_correlation=safe_corr(local0[stable],local1[stable]),
                                  split_difference_over_sqrt2_rms_px=noise_estimate,
                                  interpretation="split difference is exposure-dependent proxy repeatability, not independent physical sensor noise",
                                  brightness_center_slope_px_per100DN=q(np.linalg.norm(cell_slopes,axis=1)),
                                  brightness_slope_qualified_cells=int(np.isfinite(cell_slopes).all(-1).sum()),
                                  local_amplitude_vs_asymmetry_r=safe_corr(np.linalg.norm(static0[stable],axis=1),np.mean(np.stack([r["asymmetry"] for r in result]),axis=0)[stable]),
                                  models=model_summary))
            np.savez_compressed(out/(name+"_"+method+"_folds.npz"),
                                ideal_xy=ideal,saved_local_xy=saved_local,normalized_xy=normalized,stable=stable,
                                mean_fold0=fold_means[0],mean_fold1=fold_means[1],local_fold0=local0,local_fold1=local1,
                                brightness_slope_xy_per100DN=cell_slopes,
                                **{f"fold{f}_{k}":v for f,p in enumerate(fold_predictions) for k,v in p.items()})
        else:
            summaries.append(dict(method=method,status="insufficient_common_cells",stable_cells=int(stable.sum())))
        for info in fold_infos:
            fold_rows.append(dict(dataset=name,method=method,**info))
    return summaries,output_rows,fold_rows


def export_all_exposure_candidates(name, ideal_grid, ideal, normalized, exposures, results, out):
    """White-only engineering candidates; separate from exposure holdout scores."""
    height,width=ideal_grid.shape[:2]
    gx=np.linspace(-1,1,width)
    gy=np.linspace(-1,1,height)
    yy,xx=np.meshgrid(gy,gx,indexing="ij")
    full=np.stack([xx.ravel(),yy.ravel()],-1)
    full_design=np.column_stack([np.ones(len(full)),full])
    full_basis=bilinear_basis(full)
    output=[]
    for method,result in results.items():
        centers=np.stack([r["center"] for r in result])
        valid=np.stack([r["valid"] for r in result])
        count=valid.sum(0)
        means=np.nansum(centers,axis=0)/np.maximum(count[:,None],1)
        trained=(count>=4)&np.isfinite(ideal).all(-1)
        if trained.sum()<20:
            output.append(dict(method=method,status="insufficient_cells",trained_cells=int(trained.sum())))
            continue
        _,info=fit_models(ideal,normalized,means,trained)
        affine=full_design@info["affine_coeff_normalized_xy"]
        raw_local=full_basis@info["constrained_nodes_xy"]
        canonical_affine=full_design@info["constrained_affine_coeff_normalized_xy"]
        canonical_local=affine+raw_local-canonical_affine
        descriptions={
            "smooth_local":(affine+raw_local,"saved ideal plus all-exposure affine and smooth3x4 nonlinear residual; same model as held-out constrained_local"),
            "affine":(affine,"saved ideal plus all-exposure affine only"),
            "smooth_residual_only":(canonical_local,"saved ideal plus smooth nonlinear residual with affine gauge removed; global geometry kept at saved ideal"),
        }
        paths={}
        for label,(delta,description) in descriptions.items():
            # Saved lattice files use (y,x), whereas all fit computation is XY.
            candidate=(np.asarray(ideal_grid,dtype=np.float64).reshape(-1,2)+delta[:,::-1]).reshape(height,width,2)
            path=out/(name+"_mla_centers_"+label+"_"+method+".npy")
            np.save(path,candidate.astype(np.float32))
            paths[label]=dict(path=str(path),definition=description,
                              sample_displacement_px=q(np.linalg.norm(delta,axis=1)))
        metadata=dict(dataset=name,method=method,status="completed",exposure_labels=exposures,
                      requested_sample_cells=len(ideal),trained_cells=int(trained.sum()),
                      fit_valid_observations=int(valid[:,trained].sum()),minimum_qualified_exposures=4,
                      grid_shape_hw=[height,width],coordinate_order="YX0 native raw pixels",
                      source="all qualified averaged White exposures only; no checker/real data",
                      use="engineering candidate; not held-out model parameters or optical-axis truth",
                      paths=paths,fit=info)
        write_json(out/(name+"_"+method+"_candidates.json"),metadata)
        output.append(metadata)
    return output


def write_csv(path, rows):
    if not rows:
        return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader();writer.writerows(rows)


def synthetic_checks():
    yy,xx=np.mgrid[-3:4,-3:4]
    true=np.array([.3,-.2])
    quadratic=130-3*(xx-true[0])**2-4*(yy-true[1])**2-.3*(xx-true[0])*(yy-true[1])
    para=fit_patches(quadratic[None].astype(np.float32),np.array([[20,20]]),np.array([[20,20]]),9,"paraboloid7")
    para_error=float(np.max(abs(para["center"][0]-20-true)))
    assert para["valid"][0] and para_error<1e-5
    y,x=np.mgrid[-5:6,-5:6]
    disk=12+130/(1+np.exp((np.hypot(x-true[0],y-true[1])-3)/.1))
    one=fit_patches(disk[None].astype(np.float32),np.array([[20,20]]),np.array([[20,20]]),9,"circle11")
    two=fit_patches((.6*disk+7)[None].astype(np.float32),np.array([[20,20]]),np.array([[20,20]]),9,"circle11")
    circle_error=float(np.max(abs(one["center"][0]-20-true)))
    intensity_invariance=float(np.max(abs(one["center"]-two["center"])))
    assert one["valid"][0] and two["valid"][0] and circle_error<.03 and intensity_invariance<1e-5
    grid=np.stack(np.meshgrid(np.linspace(-1,1,9),np.linspace(-1,1,7)),-1).reshape(-1,2)
    ideal=grid*np.array([4500,3500])+[4600,3500]
    scaling=np.array([[1.0002,.0001],[-.00005,.9997]])
    transformed=ideal@scaling.T+[.4,-.3]
    recovered,coefficient=affine_fit(ideal,transformed-ideal,np.ones(len(ideal),bool))
    affine_error=float(np.max(abs(ideal+recovered-transformed)))
    assert affine_error<1e-8
    saturated=fit_patches((disk+160)[None].astype(np.float32),np.array([[20,20]]),np.array([[20,20]]),9,"circle11")
    assert not saturated["valid"][0] and saturated["reason"][0]=="saturated"
    phases=np.linspace(-.45,.45,9)
    true_centers=np.stack(np.meshgrid(phases,phases),-1).reshape(-1,2)
    profile_bias=[]
    for name,profile in [
            ("gaussian_sigma2",lambda px,py:np.exp(-((x-px)**2+(y-py)**2)/8)),
            ("truncated_paraboloid_radius4",lambda px,py:np.maximum(1-((x-px)**2+(y-py)**2)/16,0)),
            ("soft_disk_radius3",lambda px,py:1/(1+np.exp((np.hypot(x-px,y-py)-3)/.1)))]:
        batch=np.stack([12+130*profile(px,py) for px,py in true_centers]).astype(np.float32)
        fitted=fit_patches(batch,np.zeros((len(batch),2)),true_centers,9,"circle11")
        if not fitted["valid"].all():
            raise AssertionError("Known symmetric synthetic pupil profile lost coverage")
        error=fitted["center"]-true_centers
        coefficient=np.linalg.lstsq(np.column_stack([np.ones(len(batch)),-true_centers]),error,rcond=None)[0]
        profile_bias.append(dict(profile=name,known_true_center_samples=len(batch),
                                 error_component_rms_px=float(np.sqrt(np.mean(error**2))),
                                 error_norm_px=q(np.linalg.norm(error,axis=1)),
                                 rounded_center_phase_coeff_xy=coefficient))
    return dict(status="passed",paraboloid_known_shift_max_error_px=para_error,
                circle_known_soft_disk_shift_max_error_px=circle_error,
                circle_affine_intensity_max_center_difference_px=intensity_invariance,
                affine_known_translation_scaling_max_error_px=affine_error,
                saturated_patch_rejected=True,
                perfect_symmetric_profile_circle_phase_bias=profile_bias,
                interpretation="known-profile tests validate implementation; they do not certify real asymmetric pupils")


def proxy_followup(out,datasets):
    """No new image reads: matched brightness bands and pixel-phase controls."""
    summaries=[];rows=[]
    for name in datasets:
        with np.load(out/(name+"_measurements.npz")) as source:
            measurements={k:source[k] for k in source.files}
        ideal=measurements["ideal_xy"]
        norm=measurements["normalized_xy"]
        regions=measurements["regions"]
        phase=np.rint(ideal)-ideal
        cell_fold=(np.repeat(np.arange(31),41)+np.tile(np.arange(41),31))%2
        method_results=[]
        for method in METHODS:
            with np.load(out/(name+"_"+method+"_folds.npz")) as f:
                stable=f["stable"];means=[f["mean_fold0"],f["mean_fold1"]]
            predictions={key:np.full_like(ideal,np.nan) for key in ["affine","affine_plus_pixel_phase"]}
            heldout_targets=np.full_like(ideal,np.nan)
            coefficient_rows=[]
            for fold in range(2):
                train=stable&(cell_fold!=fold)
                test=stable&(cell_fold==fold)
                target_train=means[fold]-ideal
                heldout_targets[test]=(means[1-fold]-ideal)[test]
                for model,design in [
                        ("affine",np.column_stack([np.ones(len(ideal)),norm])),
                        ("affine_plus_pixel_phase",np.column_stack([np.ones(len(ideal)),norm,phase]))]:
                    coeff=np.linalg.lstsq(design[train],target_train[train],rcond=None)[0]
                    prediction=design@coeff
                    predictions[model][test]=prediction[test]
                    error=np.linalg.norm(prediction[test]-(means[1-fold]-ideal)[test],axis=1)
                    coefficient_rows.append(dict(fold=fold,model=model,train_cells=int(train.sum()),
                                                 test_cells=int(test.sum()),coefficients=coeff,
                                                 heldout_cell_and_opposite_exposure_mae_px=float(error.mean()),
                                                 heldout_component_rms_px=float(np.sqrt(np.mean((prediction[test]-(means[1-fold]-ideal)[test])**2)))))
            phase_summary={model:dict(mean_fold_mae_px=float(np.mean([r["heldout_cell_and_opposite_exposure_mae_px"] for r in coefficient_rows if r["model"]==model])),
                                     mean_fold_component_rms_px=float(np.mean([r["heldout_component_rms_px"] for r in coefficient_rows if r["model"]==model])))
                           for model in predictions}
            phase_summary["phase_coefficients_xy"]=np.mean([r["coefficients"][3:] for r in coefficient_rows if r["model"]=="affine_plus_pixel_phase"],axis=0)
            saved_local=measurements["saved_local_xy"]
            saved_mask=np.isfinite(saved_local).all(-1)
            saved_design=np.column_stack([np.ones(len(ideal)),norm,phase])
            saved_target=saved_local-ideal
            saved_coeff=np.linalg.lstsq(saved_design[saved_mask],saved_target[saved_mask],rcond=None)[0]
            phase_summary["saved_local_asset_diagnostic"]=dict(
                component_rms_before_px=float(np.sqrt(np.mean(saved_target[saved_mask]**2))),
                component_rms_after_affine_and_phase_px=float(np.sqrt(np.mean((saved_target-saved_design@saved_coeff)[saved_mask]**2))),
                phase_coefficients_xy=saved_coeff[3:],
                interpretation="single saved production local asset, in-sample description only; its original coarse detection differs from fixed-ideal patch refitting")
            phase_summary["split"]= "spatial sample checkerboard2fold, coefficients from one exposurefold and opposite cellfold; evaluate other exposurefold/cellfold"
            phase_summary["interpretation"]= "phase association is not a proof of optical center error; ideal symmetric synthetic profiles show this estimator can create such bias"
            centers=measurements[method+"_center"]
            valid=measurements[method+"_valid"]
            peak=measurements[method+"_peak"]
            low=valid&(peak>=20)&(peak<=80)
            high=valid&(peak>=150)&(peak<=240)
            low_count,high_count=low.sum(0),high.sum(0)
            valid_count=valid.sum(0)
            asymmetry=measurements[method+"_asymmetry"]
            asymmetry_mean=np.sum(np.where(valid,asymmetry,0),axis=0)/np.maximum(valid_count,1)
            contrast=measurements[method+"_contrast"]
            exposure_response=np.array([np.median(c[v]) if v.any() else np.nan for c,v in zip(contrast,valid)])
            normalized_response=contrast/np.maximum(np.nan_to_num(exposure_response,nan=1)[:,None],1e-6)
            response=np.sum(np.where(valid,normalized_response,0),axis=0)/np.maximum(valid_count,1)
            response[valid_count<2]=np.nan
            gy,gx=np.gradient(response.reshape(31,41))
            response_gradient=np.hypot(gx,gy).ravel()
            static_mean=(means[0]+means[1])/2-ideal
            phase_residual=heldout_targets-predictions["affine_plus_pixel_phase"]
            structure=dict(
                asymmetry_definition="180-degree patch mismatch/contrast about fixed integer ideal initialization; shares pixel-phase sensitivity",
                white_response_definition="qualified patch contrast divided by per-exposure qualified-cell median; then valid exposure mean",
                white_gradient_definition="finite differences on fixed31x41 sampled response grid, not a calibrated optical derivative",
                static_offset_norm_vs_asymmetry_r=safe_corr(np.linalg.norm(static_mean[stable],axis=1),asymmetry_mean[stable]),
                phase_controlled_residual_norm_vs_asymmetry_r=safe_corr(np.linalg.norm(phase_residual[stable],axis=1),asymmetry_mean[stable]),
                static_offset_norm_vs_white_gradient_r=safe_corr(np.linalg.norm(static_mean[stable],axis=1),response_gradient[stable]),
                phase_controlled_residual_norm_vs_white_gradient_r=safe_corr(np.linalg.norm(phase_residual[stable],axis=1),response_gradient[stable]),
                finite_white_gradient_cells=int(np.sum(stable&np.isfinite(response_gradient))))
            common=stable&(low_count>=2)&(high_count>=2)
            mean_low=np.sum(np.where(low[...,None],centers,0),axis=0)/np.maximum(low_count[:,None],1)
            mean_high=np.sum(np.where(high[...,None],centers,0),axis=0)/np.maximum(high_count[:,None],1)
            difference=mean_high-mean_low
            brightness=dict(fixed_peak_bands_DN=[[20,80],[150,240]],required_exposures_per_cell_per_band=2,
                            common_cells=int(common.sum()),requested_cells=len(ideal),
                            direct_high_minus_low_center_norm_px=q(np.linalg.norm(difference[common],axis=1)))
            if common.sum()>=20:
                affine,coeff=affine_fit(norm,difference,common)
                residual=difference-affine
                low_peak=np.sum(np.where(low,peak,0),axis=0)/np.maximum(low_count,1)
                high_peak=np.sum(np.where(high,peak,0),axis=0)/np.maximum(high_count,1)
                slope=difference/np.maximum(high_peak-low_peak,1)[:,None]*100
                brightness.update(affine_removed_high_minus_low_norm_px=q(np.linalg.norm(residual[common],axis=1)),
                                  affine_center_high_minus_low_xy_px=coeff[0],
                                  affine_coefficients_normalized_xy=coeff,
                                  direct_drift_norm_px_per100DN=q(np.linalg.norm(slope[common],axis=1)),
                                  interpretation="same cell and unchanged estimator window, two independent qualified brightness bands; not sensor nonlinearity attribution")
                for region in ["all","center","TL","TR","BL","BR"]:
                    selected=common if region=="all" else common&(regions==region)
                    regional=q(np.linalg.norm(difference[selected],axis=1))
                    rows.append(dict(dataset=name,method=method,region=region,qualified_cells=int(selected.sum()),
                                     mean_drift_norm_px=regional["mean"],median_drift_norm_px=regional["median"],
                                     p95_drift_norm_px=regional["p95"],
                                     signed_dx_median_px=q(difference[selected,0])["median"],
                                     signed_dy_median_px=q(difference[selected,1])["median"]))
            method_results.append(dict(method=method,pixel_phase=phase_summary,brightness_bands=brightness,
                                       asymmetry_and_white_gradient=structure))
            np.savez_compressed(out/(name+"_"+method+"_proxy_followup.npz"),ideal_xy=ideal,phase_xy=phase,
                                stable=stable,mean_low_xy=mean_low,mean_high_xy=mean_high,brightness_common=common,
                                heldout_target_delta_xy=heldout_targets,
                                normalized_white_response=response,white_response_gradient=response_gradient,
                                qualified_asymmetry=asymmetry_mean,
                                **{key+"_predicted_delta_xy":v for key,v in predictions.items()})
        circle=measurements["circle11_center"];para=measurements["paraboloid7_center"]
        circle_valid=measurements["circle11_valid"];para_valid=measurements["paraboloid7_valid"]
        both=circle_valid&para_valid
        observed=np.linalg.norm(circle-para,axis=-1)
        disagreement=dict(same_exposure_cell_pairs=int(both.sum()),requested_pairs=both.size,
                          circle_vs_paraboloid_center_difference_px=q(observed[both]),
                          interpretation="two definitions of image-defined center; repeatability of either does not arbitrate physical correctness")
        summaries.append(dict(dataset=name,methods=method_results,method_disagreement=disagreement))
    write_json(out/"proxy_followup.json",dict(protocol=PROTOCOL,datasets=summaries))
    write_csv(out/"brightness_band_regions.csv",rows)
    draw_followup(out,summaries)
    return summaries


def draw_followup(out,reports):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(reports),2,figsize=(11,2.5*len(reports)))
    for row,report in enumerate(reports):
        for col,method in enumerate(METHODS):
            with np.load(out/(report["dataset"]+"_"+method+"_proxy_followup.npz")) as d:
                stable=d["stable"]
                axes[row,col].scatter(d["phase_xy"][stable,0],d["heldout_target_delta_xy"][stable,0],s=3,alpha=.35)
                axes[row,col].set_title(report["dataset"]+" "+method)
                axes[row,col].set_xlabel("round(ideal X)-ideal X [raw px]")
                axes[row,col].set_ylabel("proxy X minus ideal X [raw px]")
    fig.tight_layout();fig.savefig(out/"pixel_phase_association.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for col,method in enumerate(METHODS):
        for report in reports:
            with np.load(out/(report["dataset"]+"_"+method+"_proxy_followup.npz")) as d:
                mask=d["brightness_common"]
                values=np.linalg.norm(d["mean_high_xy"][mask]-d["mean_low_xy"][mask],axis=1)
                if len(values):
                    values=np.sort(values)
                    axes[col].plot(values,np.arange(1,len(values)+1)/len(values),label=report["dataset"])
        axes[col].set_xscale("log");axes[col].set_xlabel("high minus low response center distance [raw px]")
        axes[col].set_ylabel("fraction of qualified same cells");axes[col].set_title(method)
        axes[col].legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/"brightness_drift_cdf.png",dpi=160);plt.close(fig)


def initialization_sensitivity(out,datasets):
    """Same real pixels/cell, neighboring integer patch initialization."""
    summaries=[];rows=[]
    for name in datasets:
        with np.load(out/(name+"_measurements.npz")) as data:
            ideal=data["ideal_xy"]
            exposures=data["exposures"]
            valid=data["circle11_valid"]
            peak=data["circle11_peak"]
        # Selection uses only White response/coverage, never corner/scene depth.
        scores=np.array([abs(float(np.median(p[v]))-130) if v.sum()>=len(ideal)//2 else np.inf
                         for p,v in zip(peak,valid)])
        ei=int(np.argmin(scores))
        cfg=load_config("configs.dataset_"+name)
        paths=[p for p in Path(cfg["paths"]["raw_calib"]["sum_dir"]).glob("*.tif")
               if p.stem.isdecimal() and int(p.stem)==int(exposures[ei])]
        if len(paths)!=1:
            raise ValueError("No unique selected exposure for initialization followup")
        image=read_image(paths[0])
        pitch=json.loads((out/(name+"_summary.json")).read_text())["pitch_px"]
        methods=[]
        for method,radius in [("circle11",5),("paraboloid7",3)]:
            fitted=[]
            offsets=[(0,0),(1,0),(-1,0),(0,1),(0,-1)]
            for offset in offsets:
                patches,integer,_=extract_patches(image,ideal+offset,radius)
                fitted.append(fit_patches(patches,integer,ideal,pitch,method))
            all_common=np.logical_and.reduce([f["valid"] for f in fitted])
            for offset,f in zip(offsets[1:],fitted[1:]):
                mask=all_common
                delta=f["center"]-fitted[0]["center"]
                metric=q(np.linalg.norm(delta[mask],axis=1))
                row=dict(dataset=name,method=method,exposure=int(exposures[ei]),
                         init_offset_x_px=offset[0],init_offset_y_px=offset[1],
                         requested_cells=len(ideal),common_cells=int(mask.sum()),
                         median_center_change_px=metric["median"],p95_center_change_px=metric["p95"],
                         signed_mean_dx_px=q(delta[mask,0])["mean"],signed_mean_dy_px=q(delta[mask,1])["mean"])
                rows.append(row)
            methods.append(dict(method=method,requested_cells=len(ideal),all_five_initialization_common_cells=int(all_common.sum()),
                                qualification_counts=[int(f["valid"].sum()) for f in fitted],offsets_xy=offsets))
        summaries.append(dict(dataset=name,path=str(paths[0]),selected_exposure=int(exposures[ei]),
                              selection="nearest median qualified peak to130DN with>=50%cells; White pixels only",
                              methods=methods))
        del image
    write_json(out/"initialization_sensitivity.json",dict(datasets=summaries,comparisons=rows,
        interpretation="same lenslet and same source image, only integer fitting-window origin shifts; these estimates are initialization-dependent image proxies, not separate physical center measurements"))
    write_csv(out/"initialization_sensitivity.csv",rows)
    return rows


def phase_corrected_local_candidates(out,datasets):
    """Registered White-only candidate; remove affine-orthogonal phase term."""
    from datetime import datetime,timezone
    registry=out/"phase_corrected_local_candidates.json"
    registered=json.loads(registry.read_text())["registered_utc"] if registry.exists() else datetime.now(timezone.utc).isoformat()
    summaries=[]
    for name in datasets:
        cfg=load_config("configs.dataset_"+name)
        assets=Path(cfg["paths"]["raw_calib"]["asset_dir"])
        ideal_grid=np.load(assets/"mla_centers_ideal.npy",mmap_mode="r")
        saved_local=np.load(assets/"mla_centers_local.npy",mmap_mode="r")
        ideal,cells,norm,_=sample_grid(ideal_grid)
        local=np.asarray(saved_local[cells[:,0],cells[:,1]],float)[:,::-1]
        valid=np.isfinite(local).all(-1)&np.isfinite(ideal).all(-1)
        spatial=np.column_stack([np.ones(len(ideal)),norm])
        phase=np.rint(ideal)-ideal
        phase_projection=np.linalg.lstsq(spatial[valid],phase[valid],rcond=None)[0]
        phase_orthogonal=phase-spatial@phase_projection
        design=np.column_stack([spatial,phase_orthogonal])
        coefficient=np.linalg.lstsq(design[valid],(local-ideal)[valid],rcond=None)[0]
        singular=np.linalg.svd(design[valid],compute_uv=False)
        rank=int(np.sum(singular>singular[0]*1e-10))
        if rank!=5:
            raise ValueError("Spatial/phase candidate design is rank deficient")
        correction_sample=phase_orthogonal@coefficient[3:]
        affine_removed=np.linalg.lstsq(spatial[valid],correction_sample[valid],rcond=None)[0]
        if np.max(abs(affine_removed))>1e-10:
            raise AssertionError("Phase candidate altered the constrained sample affine component")
        h,w=ideal_grid.shape[:2]
        yy,xx=np.meshgrid(np.linspace(-1,1,h),np.linspace(-1,1,w),indexing="ij")
        full_spatial=np.column_stack([np.ones(h*w),xx.ravel(),yy.ravel()])
        full_ideal=np.asarray(ideal_grid,float).reshape(-1,2)[:,::-1]
        full_local=np.asarray(saved_local,float).reshape(-1,2)[:,::-1].copy()
        full_valid=np.isfinite(full_local).all(-1)
        full_phase=np.rint(full_ideal)-full_ideal
        full_correction=(full_phase-full_spatial@phase_projection)@coefficient[3:]
        candidate=full_local-full_correction
        candidate[~full_valid]=full_ideal[~full_valid]
        path=out/(name+"_mla_centers_phase_corrected_local.npy")
        np.save(path,candidate[:,::-1].reshape(h,w,2).astype(np.float32))
        reread=np.load(path,mmap_mode="r")
        actual=np.asarray(reread[cells[:,0],cells[:,1]],float)[:,::-1]
        stored_correction=local-actual
        stored_affine=np.linalg.lstsq(spatial[valid],stored_correction[valid],rcond=None)[0]
        info=dict(dataset=name,registered_utc=registered,status="registered_before_scene_evaluation",
                  path=str(path),coordinate_order="YX0 native raw pixels",shape=[h,w,2],dtype="float32",
                  source_ideal=str(assets/"mla_centers_ideal.npy"),source_local=str(assets/"mla_centers_local.npy"),
                  source="saved production White-only local and ideal, fixed31x41sample; no checker/natural/test errors",
                  fit_requested_cells=len(ideal),fit_cells=int(valid.sum()),sample_cell_row_col=cells[valid],
                  model="saved_local-ideal = [1,normX,normY]*B + (phase-spatial*phase_projection)*Q; phase=round(idealXY)-idealXY",
                  removal="only affine-orthogonal phase component; remaining saved local structure retained, no independent claim to preserve/identify every nonlinear low-frequency component",
                  separation="phase bases orthogonal to spatial affine under equal fixed valid sample-cell weights; full-grid extension uses the same projection coefficients",
                  phase_projection_coefficients=phase_projection,
                  spatial_affine_coefficients_xy=coefficient[:3],phase_coefficients_xy=coefficient[3:],
                  design_rank=rank,design_condition=float(singular[0]/singular[-1]),
                  removed_affine_coeff_max_abs_exact_px=float(np.max(abs(affine_removed))),
                  removed_affine_coeff_max_abs_after_float32_px=float(np.max(abs(stored_affine))),
                  fullgrid_invalid_local_filled_ideal=int((~full_valid).sum()),
                  removed_phase_norm_px=q(np.linalg.norm(full_correction[full_valid],axis=1)),
                  interpretation="engineering candidate removing a statistical estimator phase signature; not physical center truth or validated scene improvement",
                  scene_results_used=False)
        write_json(out/(name+"_phase_corrected_local_metadata.json"),info)
        summaries.append(info)
    write_json(out/"phase_corrected_local_candidates.json",dict(registered_utc=registered,
        purpose="separate preregistered appendix candidate, not inserted into original three-lattice main table",
        datasets=summaries))
    return summaries


def validate_outputs(out,datasets):
    qualification=list(csv.DictReader((out/"qualification.csv").open(encoding="utf-8")))
    reasons=["valid_cells","low_peak","saturated","low_contrast","fit_failure","center_bound","invalid"]
    for row in qualification:
        if sum(int(row[key]) for key in reasons)!=int(row["requested_cells"]):
            raise AssertionError("Qualification categories do not partition the denominator")
    heldout=list(csv.DictReader((out/"heldout.csv").open(encoding="utf-8")))
    masks={}
    for row in heldout:
        key=tuple(row[k] for k in ["dataset","method","fold","exposure","region"])
        masks.setdefault(key,set()).add(row["evaluation_cells"])
    if any(len(value)!=1 for value in masks.values()):
        raise AssertionError("Candidate held-out model counts differ on a requested comparison")
    reports=[json.loads((out/(name+"_summary.json")).read_text()) for name in datasets]
    repeats=[anchor for report in reports for anchor in report["real_fixed_patch_repetition"]]
    if any(not r["valid_mask_identical"] or r["max_center_difference_px"]!=0 for r in repeats):
        raise AssertionError("Same real fixed patch did not repeat exactly")
    arrays=[]
    for name in datasets:
        shape=tuple(json.loads((out/(name+"_summary.json")).read_text())["grid_shape_hw"])+ (2,)
        for label in ["smooth_local_circle11","affine_circle11","smooth_residual_only_circle11","phase_corrected_local"]:
            path=out/(name+"_mla_centers_"+label+".npy")
            candidate=np.load(path,mmap_mode="r")
            if candidate.shape!=shape or candidate.dtype!=np.float32 or not np.isfinite(candidate).all():
                raise AssertionError("A source-grid candidate has invalid shape/dtype/coordinates")
            arrays.append(str(path))
    result=dict(status="passed",qualification_rows=len(qualification),exclusive_reason_counts_close_denominators=True,
                heldout_candidate_comparison_masks=len(masks),all_model_counts_equal=True,
                real_same_patch_repeat_anchors=len(repeats),real_max_center_difference_px=0.,
                whole_grid_candidate_arrays_checked=len(arrays),candidate_arrays_finite_native_shape=True,
                requested_exposures=sum(r["requested_exposure_files"] for r in reports),
                readable_exposures=sum(r["readable_exposures"] for r in reports))
    write_json(out/"validation.json",result)
    return result


def run_dataset(name,out):
    began=time.time()
    cfg=load_config("configs.dataset_"+name)
    source=Path(cfg["paths"]["raw_calib"]["sum_dir"])
    assets=Path(cfg["paths"]["raw_calib"]["asset_dir"])
    ideal_grid=np.load(assets/"mla_centers_ideal.npy",mmap_mode="r")
    local_grid=np.load(assets/"mla_centers_local.npy",mmap_mode="r")
    ideal,cells,normalized,regions=sample_grid(ideal_grid)
    saved_local=np.asarray(local_grid[cells[:,0],cells[:,1]],float)[:,::-1].copy()
    pitch=float(np.mean([np.linalg.norm(np.median(np.diff(ideal_grid,axis=axis),axis=(0,1))) for axis in [0,1]]))
    paths=sorted([p for p in source.glob("*.tif") if p.stem.isdecimal()],key=lambda p:int(p.stem))
    results={method:[] for method in METHODS}
    exposures=[]; manifests=[]; qualification=[]; affine_rows=[]; repeat_anchor=[]
    for path in paths:
        exposure=int(path.stem)
        record=dict(dataset=name,path=str(path),exposure=exposure,bytes=path.stat().st_size)
        try:
            image=read_image(path)
            if image.ndim!=2:
                raise ValueError(f"Expected 2D averaged White, got {image.shape}")
            record.update(status="read",shape=list(image.shape),dtype=str(image.dtype))
            exposures.append(exposure)
            for method,radius in [("circle11",5),("paraboloid7",3)]:
                patches,integer,_=extract_patches(image,ideal,radius)
                fit=fit_patches(patches,integer,ideal,pitch,method)
                results[method].append(fit)
                counts={str(k):int(v) for k,v in zip(*np.unique(fit["reason"],return_counts=True))}
                for region in ["all","center","TL","TR","BL","BR"]:
                    mask=np.ones(len(ideal),bool) if region=="all" else regions==region
                    valid=fit["valid"]&mask
                    qualification.append(dict(dataset=name,exposure=exposure,method=method,region=region,
                        requested_cells=int(mask.sum()),valid_cells=int(valid.sum()),
                        low_peak=int(np.sum((fit["reason"]=="low_peak")&mask)),
                        saturated=int(np.sum((fit["reason"]=="saturated")&mask)),
                        low_contrast=int(np.sum((fit["reason"]=="low_contrast")&mask)),
                        fit_failure=int(np.sum((fit["reason"]=="fit_shape_failure")&mask)),
                        center_bound=int(np.sum((fit["reason"]=="center_bound")&mask)),
                        invalid=int(np.sum((fit["reason"]=="invalid_or_boundary")&mask)),
                        median_peak_DN=q(fit["peak"][mask])["median"],
                        median_contrast_DN=q(fit["contrast"][mask])["median"],
                        median_asymmetry=q(fit["asymmetry"][valid])["median"]))
                if fit["valid"].sum()>=20:
                    predicted,coeff=affine_fit(normalized,fit["center"]-ideal,fit["valid"])
                    residual=fit["center"]-ideal-predicted
                    row=dict(dataset=name,exposure=exposure,method=method,valid_cells=int(fit["valid"].sum()),
                             offset_center_x_px=float(coeff[0,0]),offset_center_y_px=float(coeff[0,1]),
                             halfwidth_x_slope_px=float(coeff[1,0]),halfheight_x_slope_px=float(coeff[2,0]),
                             halfwidth_y_slope_px=float(coeff[1,1]),halfheight_y_slope_px=float(coeff[2,1]),
                             residual_rms_px=q(np.linalg.norm(residual[fit["valid"]],axis=1))["rms"])
                    affine_rows.append(row)
                if len(exposures)==max(1,min(5,len(paths))):
                    repeated=fit_patches(patches,integer,ideal,pitch,method)
                    common=fit["valid"]&repeated["valid"]
                    error=float(np.max(abs(fit["center"][common]-repeated["center"][common]))) if common.any() else None
                    repeat_anchor.append(dict(dataset=name,exposure=exposure,method=method,
                                              valid_mask_identical=bool(np.array_equal(fit["valid"],repeated["valid"])),
                                              repeated_valid_cells=int(common.sum()),max_center_difference_px=error))
            del image
        except (ValueError,OSError,tifffile.TiffFileError) as exc:
            record.update(status="unreadable",error=str(exc))
        manifests.append(record)
    if any(len(r)!=len(exposures) for r in results.values()):
        raise RuntimeError("Partial exposure failure cannot silently desynchronize methods")
    summary,heldout,folds=summarize_dataset(name,ideal,saved_local,normalized,regions,exposures,results,out)
    candidates=export_all_exposure_candidates(name,ideal_grid,ideal,normalized,exposures,results,out)
    np.savez_compressed(out/(name+"_measurements.npz"),ideal_xy=ideal,saved_local_xy=saved_local,
                        cell_row_col=cells,normalized_xy=normalized,regions=regions,exposures=exposures,
                        **{method+"_"+key:np.stack([r[key] for r in result])
                           for method,result in results.items() for key in result[0]})
    report=dict(dataset=name,status="completed",source=str(source),assets=str(assets),
                raw_shape_hw=manifests[0].get("shape"),grid_shape_hw=list(ideal_grid.shape[:2]),
                requested_cells=len(ideal),pitch_px=pitch,requested_exposure_files=len(paths),
                readable_exposures=len(exposures),unreadable_exposures=sum(m["status"]!="read" for m in manifests),
                exposure_labels=exposures,methods=summary,all_exposure_candidates=candidates,
                real_fixed_patch_repetition=repeat_anchor,
                elapsed_seconds=time.time()-began)
    write_json(out/(name+"_summary.json"),report)
    write_json(out/(name+"_fold_fits.json"),folds)
    write_csv(out/(name+"_manifest.csv"),manifests)
    write_csv(out/(name+"_qualification.csv"),qualification)
    write_csv(out/(name+"_affine_by_exposure.csv"),affine_rows)
    write_csv(out/(name+"_heldout.csv"),heldout)
    print(json.dumps(dict(dataset=name,elapsed_seconds=report["elapsed_seconds"],
                         methods=[dict(method=m["method"],stable_cells=m["stable_cells"],
                                       repeatability_median_px=m.get("paired_after_affine_repeatability_px",{}).get("median"),
                                       split_r=m.get("signed_local_split_correlation")) for m in summary])),flush=True)
    return report,qualification,heldout,affine_rows,manifests


def draw_figure(out,reports):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for i,report in enumerate(reports):
        ax=axes.ravel()[i]
        labels=[];numbers=[]
        for method in report["methods"]:
            if method["status"]!="completed":
                continue
            for key in ["ideal","saved_local","affine","constrained_local","local_mean"]:
                labels.append(method["method"]+" "+key)
                numbers.append(method["models"][key]["mean_exposure_mae_px"])
        ax.barh(labels,numbers)
        ax.set_title(report["dataset"]+" | held-out proxy centers")
        ax.set_xlabel("native raw pixels, mean across exposures")
        ax.tick_params(axis="y",labelsize=8)
    axes.ravel()[-1].axis("off")
    axes.ravel()[-1].text(0,.9,"Fixed cell identities; two exposure folds\nImage center proxy, not physical truth\nFailures/low/saturated cells retained\nFull denominator and spatial metrics in CSV",va="top",fontsize=12)
    fig.tight_layout();fig.savefig(out/"lattice_proxy_holdout.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(len(reports),2,figsize=(12,3*len(reports)))
    for row,report in enumerate(reports):
        for col,method in enumerate(METHODS):
            f=out/(report["dataset"]+"_"+method+"_folds.npz")
            if not f.exists():
                continue
            with np.load(f) as d:
                stable=d["stable"];xy=d["normalized_xy"][stable]
                mean=(d["local_fold0"][stable]+d["local_fold1"][stable])/2
                axes[row,col].quiver(xy[:,0],xy[:,1],mean[:,0],mean[:,1],angles="xy",scale_units="xy",scale=1)
                axes[row,col].invert_yaxis();axes[row,col].set_aspect("equal")
                axes[row,col].set_title(report["dataset"]+" "+method+" | affine-removed proxy offsets")
    fig.tight_layout();fig.savefig(out/"stable_local_structure.png",dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets",nargs="+",default=DATASETS)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--self-test-only",action="store_true")
    parser.add_argument("--summarize-only",action="store_true")
    parser.add_argument("--proxy-followup-only",action="store_true")
    parser.add_argument("--initialization-followup-only",action="store_true")
    parser.add_argument("--phase-candidate-only",action="store_true")
    parser.add_argument("--validate-only",action="store_true")
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    checks=synthetic_checks();write_json(args.out/"synthetic_checks.json",checks)
    if args.self_test_only:
        print(json.dumps(checks,indent=2));return
    if args.validate_only:
        print(json.dumps(validate_outputs(args.out,args.datasets),indent=2));return
    if args.phase_candidate_only:
        summaries=phase_corrected_local_candidates(args.out,args.datasets)
        for s in summaries:
            print(json.dumps({k:s[k] for k in ["dataset","path","fit_cells","fullgrid_invalid_local_filled_ideal","removed_affine_coeff_max_abs_exact_px","removed_phase_norm_px"]}),flush=True)
        return
    if args.initialization_followup_only:
        rows=initialization_sensitivity(args.out,args.datasets)
        print(json.dumps(rows,indent=2));return
    if args.proxy_followup_only:
        summaries=proxy_followup(args.out,args.datasets)
        for s in summaries:
            print(json.dumps(dict(dataset=s["dataset"],methods=[dict(method=m["method"],
                phase_mae=m["pixel_phase"]["affine_plus_pixel_phase"]["mean_fold_mae_px"],
                brightness_drift=m["brightness_bands"]["direct_high_minus_low_center_norm_px"])
                for m in s["methods"]])),flush=True)
        return
    reports=[];qualification=[];heldout=[];affine=[];manifest=[]
    for name in args.datasets:
        if args.summarize_only:
            reports.append(json.loads((args.out/(name+"_summary.json")).read_text()))
        else:
            report,qr,hr,ar,mr=run_dataset(name,args.out)
            reports.append(report);qualification+=qr;heldout+=hr;affine+=ar;manifest+=mr
    write_json(args.out/"summary.json",dict(protocol=PROTOCOL,synthetic_checks=checks,datasets=reports,
        followups=dict(phase_and_brightness="proxy_followup.json",window_initialization="initialization_sensitivity.json",
                       phase_corrected_local_candidate="phase_corrected_local_candidates.json",readable_findings="lattice_findings.md"),
        counts=dict(unique_white_sources=len(reports),requested_exposures=sum(r["requested_exposure_files"] for r in reports),
                    readable_exposures=sum(r["readable_exposures"] for r in reports),
                    requested_cells_per_source=31*41)))
    if not args.summarize_only:
        write_csv(args.out/"qualification.csv",qualification);write_csv(args.out/"heldout.csv",heldout)
        write_csv(args.out/"affine_by_exposure.csv",affine);write_csv(args.out/"input_manifest.csv",manifest)
    draw_figure(args.out,reports)
    proxy_followup(args.out,args.datasets)
    initialization_sensitivity(args.out,args.datasets)
    phase_corrected_local_candidates(args.out,args.datasets)
    validate_outputs(args.out,args.datasets)


if __name__=="__main__":
    main()
