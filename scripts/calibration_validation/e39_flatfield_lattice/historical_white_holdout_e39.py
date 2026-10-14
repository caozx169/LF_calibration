"""White exposure holdout on a fixed ideal MLA lattice, entirely offline.

Fits use training exposures only.  Test intensities are never used to choose a
gain, bias, White normalization, or geometry.  No replacement production map is
written.  Exposure-model residuals are not measured temporal camera noise.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile

REPO = Path(__file__).resolve().parents[3]
from algorithms.preprocess.view_sampling import estimate_lattice_unit_vectors
from configs.contracts import load_config, resolve_viewidxs

OUT = RUNS_ROOT / 'calibration/20261010_flatfield_lattice_e39/white'
DATES = ("20251222", "20260319", "20260524", "20260526", "20260526_2")
UV = np.array([[v, u] for v in range(-4, 5) for u in range(-4, 5)])
GROUPS = dict(all81=np.arange(81), center25=np.array(resolve_viewidxs("center5x5", 9)),
              circle37=np.array(resolve_viewidxs("circle3.5", 9)),
              outside_circle44=np.flatnonzero((UV**2).sum(1)>3.5**2),
              extreme_border32=np.flatnonzero(np.abs(UV).max(1)==4))
POLICIES = (("none", None, "all", False),
            ("floor08_circle37", .8, "circle", False),
            ("floor05_circle37", .5, "circle", False),
            ("inverse_circle37", 0., "circle", False),
            ("floor08_all81", .8, "all", False),
            ("floor05_all81", .5, "all", False),
            ("inverse_all81", 0., "all", False),
            ("subtract_bias_inverse_all81", 0., "all", True),
            ("subtract_bias_floor08_circle37", .8, "circle", True))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def write_csv(path, rows):
    if not rows:
        return
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def quantiles(values):
    values=np.asarray(values)
    values=values[np.isfinite(values)]
    if not len(values):return dict(n=0,p05=None,p50=None,p95=None,p99=None,max=None)
    return dict(n=len(values),**dict(zip(("p05","p50","p95","p99","max"),map(float,np.percentile(values,[5,50,95,99,100])))))


def load_image(path):
    try:return tifffile.memmap(path,mode="r")
    except ValueError:return tifffile.imread(path)


def prepare(date,out,stride):
    config=load_config("configs.dataset_"+date)
    assets=config["paths"]["raw_calib"]["asset_dir"]
    source=config["paths"]["raw_calib"]["sum_dir"]
    ideal=np.load(assets/"mla_centers_ideal.npy")
    column,row=estimate_lattice_unit_vectors(ideal)
    pp=config["preprocess"]
    h=min(pp["crop_h"],ideal.shape[0]);w=min(pp["crop_w"],ideal.shape[1])
    oy,ox=np.meshgrid(np.arange(0,h,stride),np.arange(0,w,stride),indexing="ij")
    ry=ideal.shape[0]-1-oy if pp["flip_h"] else oy
    rx=ideal.shape[1]-1-ox if pp["flip_w"] else ox
    centers=ideal[ry,rx].reshape(-1,2).astype(np.float32)
    dv=UV[:,0]*(-1 if pp["flip_h"] else 1)
    du=UV[:,1]*(-1 if pp["flip_w"] else 1)
    mx=(centers[None,:,1]+du[:,None]*column[0]+dv[:,None]*row[0]).astype(np.float32)
    my=(centers[None,:,0]+du[:,None]*column[1]+dv[:,None]*row[1]).astype(np.float32)
    paths=sorted((p for p in source.glob("*.tif") if p.stem.replace(".","",1).isdigit()),key=lambda p:float(p.stem))
    good,issues=[],[]
    sensor_shape=None
    for p in paths:
        try:
            with tifffile.TiffFile(p) as tf:
                shape=tf.pages[0].shape
                if len(shape)!=2:raise ValueError(f"not 2D: {shape}")
                if sensor_shape is None:sensor_shape=shape
                if shape!=sensor_shape:raise ValueError(f"shape {shape} differs from {sensor_shape}")
            good.append(p)
        except Exception as e:issues.append(dict(path=str(p),reason=repr(e)))
    sh,sw=sensor_shape
    ix=np.rint(mx*32).astype(np.int64);iy=np.rint(my*32).astype(np.int64)
    x0=ix//32;y0=iy//32;fx=(ix%32)/32.;fy=(iy%32)/32.
    geometric=(mx>=0)&(mx<=sw-1)&(my>=0)&(my<=sh-1)
    xa=np.clip(x0,0,sw-1);xb=np.clip(x0+1,0,sw-1)
    ya=np.clip(y0,0,sh-1);yb=np.clip(y0+1,0,sh-1)
    flattened=np.stack([ya*sw+xa,ya*sw+xb,yb*sw+xa,yb*sw+xb],axis=-1)
    weights=np.stack([(1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy],axis=-1)
    unique,inverse=np.unique(flattened,return_inverse=True)
    inverse=inverse.reshape(flattened.shape)
    yy,xx=divmod(unique,sw)
    samples=[]
    used=[]
    for p in good:
        try:
            samples.append(np.asarray(load_image(p)[yy,xx],dtype=np.float32).copy())
            used.append(p)
        except Exception as e:issues.append(dict(path=str(p),reason=repr(e)))
    y=np.stack(samples)
    t=np.array([float(p.stem) for p in used],float)
    saved=np.asarray(load_image(assets/"slope_map.tif")[yy,xx],dtype=float)
    saved_bias=np.asarray(load_image(assets/"bias_map.tif")[yy,xx],dtype=float)
    # A full image is read once to compare the sparse bilinear kernel to the
    # actual production OpenCV INTER_LINEAR implementation.
    probe=load_image(used[len(used)//2])
    interpolated=(y[len(used)//2][inverse]*weights).sum(-1)
    actual=cv2.remap(np.asarray(probe,np.float32),mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    anchor=float(np.max(np.abs(actual-interpolated)))
    region=np.where((np.abs(centers[:,1]-sw/2)<sw/4)&(np.abs(centers[:,0]-sh/2)<sh/4),"C",
                    np.where(centers[:,0]<sh/2,np.where(centers[:,1]<sw/2,"TL","TR"),
                             np.where(centers[:,1]<sw/2,"BL","BR")))
    info=dict(dataset=date,raw_source=str(source),asset_dir=str(assets),raw_shape_hw=list(sensor_shape),
              ideal_shape=list(ideal.shape),actual_cropped_MLA_shape_hw=[h,w],spatial_sampling_stride=stride,
              sampled_spatial_shape=list(oy.shape),sampled_spatial_count=len(centers),raw_query_pixel_count=len(unique),
              candidate_numeric_tiffs=len(paths),valid_exposure_tiffs=len(used),read_issues=issues,
              exposure_values=t.tolist(),exposure_paths=[str(p) for p in used],
              exposure_metadata="numeric filenames as inherited units; not independently measured shutter times",
              repeated_exposure_label_count=int(len(t)-len(np.unique(t))),
              reuse=["20251031 uses same White/MLA, but flip_w differs"] if date=="20251222" else ["20260604 reuses these White/MLA assets"] if date=="20260526_2" else [],
              frozen_geometry=dict(flip_h=pp["flip_h"],flip_w=pp["flip_w"],column_unit_xy=column.tolist(),row_unit_xy=row.tolist()),
              opencv_sample_anchor_max_dn=anchor,output_scale_dn=pp["output_scale"],
              known_prior_source_QC_exposures=[11.] if date=="20251222" else [20.] if date=="20260526_2" else [],
              noise_boundary="No repeated temporal frames are used. Gain/G^2 are deterministic noise transfer coefficients; exposure residuals include labels, nonlinearity, drift and mean-image processing.")
    info["bias_boundary"]="Fitted affine intercept, not certified sensor dark/black-level. No matching independent dark exposure is bound to this experiment."
    folder=out/date;folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/"sampled_input.npz",y_raw=y,exposure=t,raw_flat_index=unique,
                        sampler_raw_pixel_index=inverse,sampler_weights=weights,maps_x=mx,maps_y=my,
                        centers_yx=centers,uv_vu=UV,geometric_support=geometric,region=region,
                        saved_slope=saved,saved_bias=saved_bias)
    return info,dict(y=y.astype(float),t=t,inv=inverse,w=weights,geometric=geometric,region=region,
                     saved=saved,saved_bias=saved_bias,paths=used)


def fit(y,t,train):
    mask=np.isfinite(y)&(y>10)&(y<250)&train[:,None]
    n=mask.sum(0);st=(mask*t[:,None]).sum(0);sy=np.where(mask,y,0).sum(0)
    stt=(mask*t[:,None]**2).sum(0);sty=(np.where(mask,y,0)*t[:,None]).sum(0)
    denominator=n*stt-st**2
    good=(n>=3)&(denominator>1e-9)
    a=np.divide(n*sty-st*sy,denominator,out=np.full_like(st,np.nan),where=good)
    b=np.divide(sy-a*st,n,out=np.full_like(st,np.nan),where=good)
    residual=np.where(mask,y-(a[None]*t[:,None]+b[None]),0)
    sigma2=np.divide(np.sum(residual**2,axis=0),n-2,out=np.full_like(st,np.nan),where=good)
    var_b=np.divide(sigma2*stt,denominator,out=np.full_like(st,np.nan),where=good)
    return dict(a=a,b=b,valid=good&(a>0),n=n,sigma=np.sqrt(sigma2),var_b=var_b)


def sample(values,d):
    return (values[d["inv"]]*d["w"]).sum(-1)


def make_gains(a,scale,floor,scope):
    if floor is None:return np.ones_like(a)
    normalized=np.clip(a/scale,1e-12,1)
    gain=1/np.maximum(normalized,floor*normalized[40:41])
    if scope=="circle":
        gain[np.setdiff1d(np.arange(81),GROUPS["circle37"])]=1
    return gain


def metrics(output,center_output,common,target,reference_scale,output_scale):
    values=output[common]
    if not len(values):return None
    center=np.broadcast_to(center_output,output.shape)[common]
    return dict(n=len(values),angular_mae_dn=float(np.mean(np.abs(values-center))),
                angular_mae_fraction=float(np.mean(np.abs(values-center))/reference_scale),
                target_mae_dn=float(np.mean(np.abs(values-target))),
                potential_output_clip_fraction=float(np.mean((values<0)|(values>output_scale))))


def run(date,info,d,out,qc_sensitivity=True):
    y,t=d["y"],d["t"]
    group_rows,view_rows,commutation_rows,folds,region_rows=[],[],[],[],[]
    protocols=["all_inherited_labels"]
    if qc_sensitivity and info["known_prior_source_QC_exposures"]:protocols.append("prior_QC_training_only_isolation")
    sample_sigma_noise=[]
    primary_pointwise=[]
    for protocol in protocols:
      for fold in (0,1):
        train=np.arange(len(t))%2!=fold
        if protocol!="all_inherited_labels":train &= ~np.isin(t,info["known_prior_source_QC_exposures"])
        test=np.arange(len(t))%2==fold
        f=fit(y,t,train)
        a,b=sample(f["a"],d),sample(f["b"],d)
        fit_valid=f["valid"][d["inv"]].all(-1)&d["geometric"]
        scale=float(np.percentile(a[fit_valid],99.95))
        variance_baseline=np.sum(d["w"]**2,axis=-1)
        weights=d["w"];neighbor_a=f["a"][d["inv"]]
        slope_cv=np.sqrt(np.sum(weights*(neighbor_a-a[...,None])**2,axis=-1))/np.maximum(a,1e-12)
        phase=1-np.sum(weights**2,axis=-1)
        raw_gain=scale/f["a"]
        inverse_jensen_ratio=a*sample(1/f["a"],d)-1
        affine_bias_commutator=sample(f["b"]*raw_gain,d)-b*scale/a
        before_variance=np.sum(weights**2*raw_gain[d["inv"]]**2,axis=-1)/variance_baseline
        after_variance=(scale/a)**2
        sigma_v=np.sqrt(np.sum(weights**2*f["sigma"][d["inv"]]**2,axis=-1))
        bias_se_v=np.sqrt(np.sum(weights**2*f["var_b"][d["inv"]],axis=-1))
        fold_info=dict(dataset=date,protocol=protocol,fold=fold,train_exposures=t[train].tolist(),test_exposures=t[test].tolist(),
                       training_raw_pixel_fit_fraction=float(f["valid"].mean()),normalization_training_slope_p9995=scale,
                       interpolated_bias_dn=quantiles(b[fit_valid]),intercept_standard_error_proxy_dn=quantiles(bias_se_v[fit_valid]),
                       exposure_model_residual_sigma_proxy_dn=quantiles(sigma_v[fit_valid]),
                       normalization_boundary="Sparse spatial grid over all81 training slopes; same scale for all candidate policies, not the full-resolution production percentile")
        folds.append(fold_info)
        gains={name:make_gains(a,scale,floor,scope) for name,floor,scope,subtract in POLICIES}
        for i in np.flatnonzero(test):
          raw=y[i];yv=sample(raw,d)
          test_valid=((raw[d["inv"]]>10)&(raw[d["inv"]]<250)&np.isfinite(raw[d["inv"]])).all(-1)
          own=fit_valid&test_valid
          common=own&own[40:41]
          target=scale*t[i]
          prediction=a*t[i]+b
          before=sample(raw*raw_gain,d)
          before_bias=sample((raw-f["b"])*raw_gain,d)
          after=yv*scale/a
          after_bias=(yv-b)*scale/a
          for group,indices in GROUPS.items():
            m=common[indices]
            complete=m.all(0)
            for name,floor,scope,subtract in POLICIES:
              output=(yv-b if subtract else yv)*gains[name]
              oc=output[40:41]
              for band,bandmask in (("all",np.ones_like(m)),("dark10_40",yv[indices]<40),
                                    ("mid40_180",(yv[indices]>=40)&(yv[indices]<180)),("bright180_250",yv[indices]>=180)):
                mask=m&bandmask
                result=metrics(output[indices],oc,mask,target,target,info["output_scale_dn"])
                if result is None:continue
                cv=None
                if band=="all" and complete.any():
                    v=output[indices][:,complete]
                    cv=float(np.mean(np.std(v,axis=0)/np.maximum(np.abs(np.mean(v,axis=0)),1e-6)))
                group_rows.append(dict(dataset=date,protocol=protocol,fold=fold,exposure=float(t[i]),source_path=str(d["paths"][i]),
                                       group=group,policy=name,response_band=band,**result,
                                       complete_spatial_n=int(complete.sum()),complete_group_cv=cv,
                                       gain_p50=float(np.median(gains[name][indices][mask])),gain_p95=float(np.percentile(gains[name][indices][mask],95)),
                                       noise_variance_multiplier_p95=float(np.percentile(gains[name][indices][mask]**2,95)),
                                       exposure_prediction_mae_dn=float(np.mean(np.abs(prediction[indices][mask]-yv[indices][mask])))))
              if protocol=="all_inherited_labels":
                for region in ("TL","TR","C","BL","BR"):
                    mask=m&(d["region"]==region)[None]
                    result=metrics(output[indices],oc,mask,target,target,info["output_scale_dn"])
                    if result:region_rows.append(dict(dataset=date,fold=fold,exposure=float(t[i]),group=group,policy=name,region_raw_sensor=region,**result))
          if protocol=="all_inherited_labels":
            for name,_,_,subtract in POLICIES:
              output=(yv-b if subtract else yv)*gains[name]
              for v,(dv,du) in enumerate(UV):
                mask=common[v]
                if not mask.any():
                    view_rows.append(dict(dataset=date,fold=fold,exposure=float(t[i]),view_zero=v,dv=int(dv),du=int(du),policy=name,n=0))
                    continue
                result=metrics(output[v:v+1],output[40:41],mask[None],target,target,info["output_scale_dn"])
                view_rows.append(dict(dataset=date,fold=fold,exposure=float(t[i]),source_path=str(d["paths"][i]),
                                      view_zero=v,dv=int(dv),du=int(du),policy=name,**result,
                                      baseline_test_own_support=int(test_valid[v].sum()),fit_support=int(fit_valid[v].sum()),
                                      low_or_invalid_raw_neighbor_count=int((raw[d["inv"][v]]<=10).any(-1).sum()),
                                      saturated_raw_neighbor_count=int((raw[d["inv"][v]]>=250).any(-1).sum()),
                                      gain_p95=float(np.percentile(gains[name][v,mask],95)),
                                      linear_prediction_mae_dn=float(np.mean(np.abs(prediction[v,mask]-yv[v,mask])))))
            for subtract,pre,post in ((False,before,after),(True,before_bias,after_bias)):
                difference=np.abs(pre-post)
                for group,indices in GROUPS.items():
                    m=common[indices];delta=difference[indices][m]
                    if not len(delta):continue
                    g=slope_cv[indices][m];p=phase[indices][m]
                    jensen=inverse_jensen_ratio[indices][m]
                    predicted_bias=affine_bias_commutator[indices][m]
                    signed=(pre-post)[indices][m]
                    for stratifier,values in (("all",None),("White_neighbor_cv",g),("interpolation_phase_1_sumw2",p)):
                        edges=[-np.inf,np.inf] if values is None else np.unique(np.r_[-np.inf,np.percentile(values,[25,50,75]),np.inf])
                        for q in range(len(edges)-1):
                            take=np.ones(len(delta),bool) if values is None else (values>edges[q])&(values<=edges[q+1])
                            if not take.any():continue
                            commutation_rows.append(dict(dataset=date,protocol=protocol,fold=fold,exposure=float(t[i]),group=group,
                                                         subtract_bias=subtract,stratifier=stratifier,stratum=q,n=int(take.sum()),
                                                         delta_dn_mean=float(delta[take].mean()),delta_dn_p95=float(np.percentile(delta[take],95)),
                                                         relative_delta_mean=float(delta[take].mean()/target),
                                                         White_neighbor_cv_median=float(np.median(g[take])),phase_median=float(np.median(p[take])),
                                                         inverse_Jensen_ratio_median=float(np.median(jensen[take])),
                                                         affine_bias_commutator_abs_mean_dn=float(np.mean(np.abs(predicted_bias[take]))),
                                                         residual_commutator_after_affine_bias_model_mean_dn=float(np.mean(np.abs(signed[take]-(0 if subtract else predicted_bias[take])))),
                                                         independent_unit_raw_noise_variance_pre_p95=float(np.percentile(before_variance[indices][m][take],95)),
                                                         independent_unit_raw_noise_variance_post_p95=float(np.percentile(after_variance[indices][m][take],95))))
                    if subtract and group=="all81":
                        step=max(1,len(delta)//2500)
                        primary_pointwise.append(np.c_[g[::step],p[::step],delta[::step]/target])
    write_csv(out/date/"group_exposure_metrics.csv",group_rows)
    write_csv(out/date/"view_exposure_metrics.csv",view_rows)
    write_csv(out/date/"region_exposure_metrics.csv",region_rows)
    write_csv(out/date/"pre_post_sampling.csv",commutation_rows)
    write_json(out/date/"folds.json",folds)
    if primary_pointwise:np.savez_compressed(out/date/"commutation_plot_samples.npz",values=np.concatenate(primary_pointwise))
    # Aggregate by exposure as the unit; uneven surviving pixel counts must
    # not silently weight bright exposures or central views more heavily.
    aggregates=[]
    for protocol in protocols:
      for group in GROUPS:
       for name,*_ in POLICIES:
        rr=[r for r in group_rows if r["protocol"]==protocol and r["group"]==group and r["policy"]==name and r["response_band"]=="all"]
        if not rr:continue
        cv=[r["complete_group_cv"] for r in rr if r["complete_group_cv"] is not None]
        aggregates.append(dict(dataset=date,protocol=protocol,group=group,policy=name,evaluation_exposure_count=len(rr),
                               angular_mae_fraction_exposure_mean=float(np.mean([r["angular_mae_fraction"] for r in rr])),
                               angular_mae_dn_exposure_mean=float(np.mean([r["angular_mae_dn"] for r in rr])),
                               target_mae_dn_exposure_mean=float(np.mean([r["target_mae_dn"] for r in rr])),
                               gain_p95_exposure_median=float(np.median([r["gain_p95"] for r in rr])),
                               noise_variance_multiplier_p95_exposure_median=float(np.median([r["noise_variance_multiplier_p95"] for r in rr])),
                               potential_clip_fraction_exposure_mean=float(np.mean([r["potential_output_clip_fraction"] for r in rr])),
                               common_complete_support_exposure_min_max=[min(r["complete_spatial_n"] for r in rr),max(r["complete_spatial_n"] for r in rr)],
                               complete_group_cv_exposure_mean=float(np.mean(cv)) if cv else None))
    return dict(source=info,folds=folds,aggregates=aggregates,
                row_counts=dict(groups=len(group_rows),views=len(view_rows),regions=len(region_rows),commutation=len(commutation_rows)))


def synthetic_anchors():
    weights=np.array([.09,.21,.21,.49]);a=np.array([1.,2.,3.,4.]);b=np.array([.2,-.3,.4,-.1]);t=3.2;scale=4.
    y=a*t+b
    pre=np.sum(weights*(y-b)*scale/a)
    post=(np.sum(weights*y)-np.sum(weights*b))*scale/np.sum(weights*a)
    integer_weights=np.array([0.,1.,0.,0.])
    arbitrary=np.array([9.,13.,21.,37.])
    integer_pre=np.sum(integer_weights*arbitrary*scale/a)
    integer_post=np.sum(integer_weights*arbitrary)*scale/np.sum(integer_weights*a)
    times=np.array([1.,2.,3.,4.,5.,6.])
    slopes=np.array([17.,23.,35.]);biases=np.array([.25,-.1,.4])
    measurements=times[:,None]*slopes[None]+biases[None]
    training=np.array([True,False,True,False,True,False])
    fitted=fit(measurements,times,training)
    prediction=fitted["a"][None]*times[~training,None]+fitted["b"][None]
    heldout_error=float(np.max(np.abs(prediction-measurements[~training])))
    error=float(abs(pre-post));integer_error=float(abs(integer_pre-integer_post))
    if not np.all(np.isfinite([error,integer_error,heldout_error])) or max(error,integer_error,heldout_error)>1e-11:
        raise ValueError("Affine/heldout/interpolation synthetic anchor failed")
    return dict(affine_ideal_bias_subtracted_pre_post_max_abs=error,
                integer_coordinate_commutation_abs=integer_error,
                known_affine_train_only_heldout_prediction_max_dn=heldout_error,
                angular_groups={k:len(v) for k,v in GROUPS.items()},
                boundary="Noncommutation on real heldouts is an empirical residual/gradient/phase effect, not proof that interpolation changes a perfect affine radiometric model")


def white_self_division_anchor(result,out):
    """Show the actual self-division identity at deliberately different maps."""
    info=result["source"];date=info["dataset"]
    cache=np.load(out/date/"sampled_input.npz",allow_pickle=False)
    mx,my=cache["maps_x"],cache["maps_y"]
    path=Path(info["exposure_paths"][len(info["exposure_paths"])//2])
    white=np.asarray(load_image(path),np.float32)
    base=cv2.remap(white,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    rows=[]
    for dx,dy in ((0.,0.),(-.5,0.),(-.2,0.),(.2,0.),(.5,0.),(0.,-.5),(0.,-.2),(0.,.2),(0.,.5)):
        shifted=cv2.remap(white,mx+dx,my+dy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        valid=np.isfinite(shifted)&(shifted>0)
        self_ratio=shifted[valid]/shifted[valid]
        common=valid&np.isfinite(base)&(base>0)
        changed=np.abs(shifted[common]-base[common])
        rows.append(dict(dataset=date,white_source=str(path),known_map_shift_raw_xy=[dx,dy],
                         positive_samples=int(valid.sum()),ratio_minus1_abs_max=float(np.max(np.abs(self_ratio-1))),
                         shifted_sample_vs_ideal_abs_dn=quantiles(changed)))
    return dict(rows=rows,boundary="Numerical algebraic identity on the same White image sampled at known different positions; not a measured geometric failure. A White self-division score cannot certify lattice geometry. Exposure holdout remains conditional on fixed geometry.")


def delivery_tables(results,out):
    """Small explicit-support tables derived from frozen per-exposure results."""
    main,edge,support,commutation,qc,bands=[],[],[],[],[],[]
    for result in results:
        date=result["source"]["dataset"]
        with (out/date/"group_exposure_metrics.csv").open(encoding="utf-8-sig",newline="") as stream:
            group_rows=list(csv.DictReader(stream))
        with (out/date/"pre_post_sampling.csv").open(encoding="utf-8-sig",newline="") as stream:
            prepost_rows=list(csv.DictReader(stream))
        primary=[r for r in group_rows if r["protocol"]=="all_inherited_labels" and r["response_band"]=="all"]
        for group in GROUPS:
          for band in ("dark10_40","mid40_180","bright180_250"):
            for policy,*_ in POLICIES:
                rows=[r for r in group_rows if r["protocol"]=="all_inherited_labels" and r["group"]==group and r["response_band"]==band and r["policy"]==policy]
                if rows:
                    bands.append(dict(dataset=date,group=group,response_band=band,policy=policy,evaluation_exposure_count=len(rows),
                                      common_test_angular_samples_sum=sum(int(r["n"]) for r in rows),
                                      angular_mae_percent=100*float(np.mean([float(r["angular_mae_fraction"]) for r in rows])),
                                      angular_mae_dn=float(np.mean([float(r["angular_mae_dn"]) for r in rows])),
                                      target_mae_dn=float(np.mean([float(r["target_mae_dn"]) for r in rows])),
                                      boundary="Bands are fixed using uncorrected test intensity. They have their own nonempty-exposure supports, so averaging the three band means does not recover the all-response mean."))
        circle={r["policy"]:r for r in result["aggregates"] if r["protocol"]=="all_inherited_labels" and r["group"]=="circle37"}
        pp=[r for r in prepost_rows if r["group"]=="circle37" and r["stratifier"]=="all" and r["subtract_bias"]=="False"]
        full=[r for r in primary if r["group"]=="circle37" and r["policy"]=="inverse_all81"]
        fold_scale={int(r["fold"]):r["normalization_training_slope_p9995"] for r in result["folds"] if r["protocol"]=="all_inherited_labels"}
        row=dict(dataset=date,valid_source_exposures=result["source"]["valid_exposure_tiffs"],
                 circle37_test_exposures_with_common_support=len(full),
                 circle37_common_test_angular_samples_sum=sum(int(r["n"]) for r in full),
                 circle37_common_complete_MLA_min_max=circle["none"]["common_complete_support_exposure_min_max"],
                 none_angular_mae_percent=100*circle["none"]["angular_mae_fraction_exposure_mean"],
                 current_floor08_circle37_angular_mae_percent=100*circle["floor08_circle37"]["angular_mae_fraction_exposure_mean"],
                 full_inverse_angular_mae_percent=100*circle["inverse_all81"]["angular_mae_fraction_exposure_mean"],
                 bias_full_inverse_angular_mae_percent=100*circle["subtract_bias_inverse_all81"]["angular_mae_fraction_exposure_mean"],
                 full_target_mae_dn=circle["inverse_all81"]["target_mae_dn_exposure_mean"],
                 full_target_mae_percent=100*float(np.mean([float(r["target_mae_dn"])/(fold_scale[int(r["fold"])]*float(r["exposure"])) for r in full])),
                 pre_post_full_inverse_abs_difference_dn=float(np.mean([float(r["delta_dn_mean"]) for r in pp])),
                 pre_post_full_inverse_abs_difference_percent=100*float(np.mean([float(r["relative_delta_mean"]) for r in pp])),
                 gain_p95_full_inverse=circle["inverse_all81"]["gain_p95_exposure_median"])
        main.append(row)
        for r in result["aggregates"]:
            if r["group"]=="extreme_border32" and r["protocol"]=="all_inherited_labels":
                edge.append(dict(dataset=date,policy=r["policy"],angular_mae_percent=100*r["angular_mae_fraction_exposure_mean"],
                                 target_mae_dn=r["target_mae_dn_exposure_mean"],gain_p95_exposure_median=r["gain_p95_exposure_median"],
                                 noise_variance_multiplier_p95_exposure_median=r["noise_variance_multiplier_p95_exposure_median"],
                                 angular_scope_boundary="Current circle37 leaves these 32 edge-view outputs uncorrected; its angular error uses the rescaled center and cannot be read as deterioration of the original edge outputs."))
        cache=np.load(out/date/"sampled_input.npz",allow_pickle=False)
        y,t=cache["y_raw"].astype(float),cache["exposure"]
        inv,geometric=cache["sampler_raw_pixel_index"],cache["geometric_support"]
        for fold in (0,1):
            train=np.arange(len(t))%2!=fold
            fitted=fit(y,t,train)
            fv=fitted["valid"][inv].all(-1)&geometric
            cm=fv[GROUPS["circle37"]]&fv[40:41]
            rows=[r for r in full if int(r["fold"])==fold]
            support.append(dict(dataset=date,fold=fold,train_exposure_count=int(train.sum()),test_roster_count=int((~train).sum()),
                                test_exposure_count_nonempty=len(rows),train_fit_common_circle37_angular_samples=int(cm.sum()),
                                train_fit_complete_circle37_MLA=int(cm.all(0).sum()),
                                test_common_circle37_angular_samples_sum=sum(int(r["n"]) for r in rows),
                                test_common_complete_circle37_MLA_min_max=[min(int(r["complete_spatial_n"]) for r in rows),max(int(r["complete_spatial_n"]) for r in rows)] if rows else [0,0],
                                interpretation="Train count is geometrically valid fitted angular locations, not exposure-times-location samples. Test count sums valid angular locations over its test exposures."))
        for group in ("center25","circle37","extreme_border32","all81"):
          for subtract in ("False","True"):
            rows=[r for r in prepost_rows if r["group"]==group and r["stratifier"]=="all" and r["subtract_bias"]==subtract]
            commutation.append(dict(dataset=date,group=group,subtract_bias=subtract=="True",evaluation_exposure_count=len(rows),
                                    abs_difference_dn_exposure_mean=float(np.mean([float(r["delta_dn_mean"]) for r in rows])),
                                    abs_difference_percent_exposure_mean=100*float(np.mean([float(r["relative_delta_mean"]) for r in rows])),
                                    abs_difference_dn_p95_exposure_mean=float(np.mean([float(r["delta_dn_p95"]) for r in rows]))))
        if result["source"]["known_prior_source_QC_exposures"]:
            for group in GROUPS:
                for policy in ("floor08_circle37","inverse_all81","subtract_bias_inverse_all81"):
                    pair={r["protocol"]:r for r in result["aggregates"] if r["group"]==group and r["policy"]==policy}
                    if len(pair)<2:continue
                    base=pair["all_inherited_labels"];isolated=pair["prior_QC_training_only_isolation"]
                    qc.append(dict(dataset=date,group=group,policy=policy,
                                   primary_angular_mae_percent=100*base["angular_mae_fraction_exposure_mean"],
                                   train_isolation_angular_mae_percent=100*isolated["angular_mae_fraction_exposure_mean"],
                                   primary_target_mae_dn=base["target_mae_dn_exposure_mean"],
                                   train_isolation_target_mae_dn=isolated["target_mae_dn_exposure_mean"],
                                   boundary="Prior source-QC label is excluded only from training. Test roster is unchanged; this does not identify exposure time or certify a repaired map."))
    result=dict(aggregation="Each nonempty test exposure has equal weight, not a pooled pixel mean and not a simple mean of the two fold means. Policies within a source/group share the same per-exposure support. Supports differ by source/group.",
                pre_post_contract="Commutation uses unclipped S/a on both raw pixels and interpolated responses. Policy make_gains clips a/S above 1 like production, so the commutation diagnostic is not an exact replay of that upper-tail clipping.",
                circle37_main=main,extreme_border32=edge,circle37_fold_support=support,pre_post=commutation,prior_QC_training_only_sensitivity=qc,response_bands=bands)
    write_json(out/"delivery_tables.json",result)
    for name,rows in (("circle37_main",main),("extreme_border32",edge),("circle37_fold_support",support),("pre_post_aggregate",commutation),("prior_QC_sensitivity",qc),("response_band_aggregate",bands)):
        write_csv(out/(name+".csv"),rows)
    return result


def figures(results,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(16,4.5),layout="constrained")
    for k,result in enumerate(results):
        for j,group in enumerate(("center25","circle37","extreme_border32")):
            compare=("none","floor08_all81","floor05_all81","inverse_all81","subtract_bias_inverse_all81") if group=="extreme_border32" else ("none","floor08_circle37","floor05_circle37","inverse_all81","subtract_bias_inverse_all81")
            rows={r["policy"]:r for r in result["aggregates"] if r["group"]==group and r["protocol"]=="all_inherited_labels"}
            axs[j].plot(range(len(compare)),[100*rows[p]["angular_mae_fraction_exposure_mean"] for p in compare],".-",label=result["source"]["dataset"])
            axs[j].set_title(group+" (shared valid support)")
            axs[j].set_xticks(range(len(compare)),compare,rotation=35,ha="right")
            axs[j].set_ylabel("Angular residual / training S*t (%)",fontsize=10)
    axs[0].legend(fontsize=8)
    fig.savefig(out/"heldout_policy_comparison.png",dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for result in results:
        date=result["source"]["dataset"]
        data=np.load(out/date/"commutation_plot_samples.npz")["values"]
        for j,idx in enumerate((0,1)):
            order=np.argsort(data[:,idx]);parts=np.array_split(order,12)
            axs[j].plot([np.median(data[p,idx]) for p in parts],[100*np.median(data[p,2]) for p in parts],".-",label=date)
    axs[0].set_xlabel("within-interpolation-kernel White slope CV")
    axs[1].set_xlabel("OpenCV subpixel mixing: 1 - sum(weights^2)")
    for ax in axs:ax.set_ylabel("median |pre inverse - post inverse| / S*t (%)")
    axs[0].legend(fontsize=8);fig.savefig(out/"pre_post_sampling_dependence.png",dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--datasets",nargs="+",choices=DATES,default=list(DATES))
    parser.add_argument("--stride",type=int,default=16)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--no-qc-sensitivity",action="store_true")
    parser.add_argument("--summarize-existing",action="store_true",help="Rebuild derived summaries/anchors/figures without repeating source fitting")
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    results=[]
    for date in args.datasets:
        if args.summarize_existing:
            result=json.loads((args.out/(date+"_summary.json")).read_text(encoding="utf8"))
            result["source"]["bias_boundary"]="Fitted affine intercept, not certified sensor dark/black-level. No matching independent dark exposure is bound to this experiment."
        else:
            info,data=prepare(date,args.out,args.stride)
            print(json.dumps(dict(dataset=date,loaded_exposures=info["valid_exposure_tiffs"],raw_queries=info["raw_query_pixel_count"],opencv_anchor=info["opencv_sample_anchor_max_dn"])),flush=True)
            result=run(date,info,data,args.out,not args.no_qc_sensitivity)
        result["white_self_division_known_map_shift_anchor"]=white_self_division_anchor(result,args.out)
        results.append(result)
        write_json(args.out/(date+"_summary.json"),result)
        print(json.dumps(dict(dataset=date,done=result["row_counts"])),flush=True)
    summary=dict(protocol="Two interleaved exposure folds, only training frames fit per-raw-pixel slope/bias and common normalization; fixed saved ideal lattice/flip/crop",
                 sensor_validity="All four contributing sensor pixels 10<DN<250, >=3 valid training exposures, positive fitted slope; angular metrics also require same-MLA center support",
                 temporal_noise_measured=False,synthetic_anchors=synthetic_anchors(),results=results,
                 restrictions=["The heldout White is a new exposure, not an independent surface/illumination/camera session.",
                               "Absolute gain normalization uses the sparse training grid; no production replacement map or scene/depth accuracy claim.",
                               "No data-driven removal in primary all-inherited-label protocol. Prior known anomaly isolation is secondary and only changes training frames.",
                               "The ideal lattice is frozen. Comparing pre/post inverse does not re-estimate MLA centers or prove their physical accuracy.",
                               "The pre/post commutation diagnostic uses unclipped S/a; candidate policy maps additionally clip a/S above 1 to follow production normalization.",
                               "Saved geometry may have used all original White exposures; this is a radiometric holdout conditional on fixed geometry, not a full frontend train-only calibration.",
                               "The fitted bias is an affine intercept and may include illumination, stray light, processing and label/model errors; it is not an independently verified sensor dark map.",
                               "Group masks overlap: center25 lies within circle37; extreme_border32 lies within outside_circle44."])
    write_json(args.out/"summary.json",summary)
    write_csv(args.out/"policy_aggregate.csv",[r for d in results for r in d["aggregates"]])
    delivery_tables(results,args.out)
    figures(results,args.out)


if __name__=="__main__":main()
