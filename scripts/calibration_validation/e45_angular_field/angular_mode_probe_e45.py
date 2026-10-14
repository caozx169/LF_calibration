"""E45 existing-field angular modes. No model fit or calibration is replaced.

Reads55 frozen E43 training fits, their E41 checker-coordinate source packets,
and the explicitly bound current production offset functions. Only this
diagnostic's new output folder is written; test scores never choose a model.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT

import csv
import itertools
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull
from threadpoolctl import threadpool_limits
import torch

REPO=Path(__file__).resolve().parents[3]
from scripts.calibration_validation.common.texture_sl_corner_bridge import sample_field
from configs.contracts import load_config,field_asset_paths,load_field_calibration
from pipelines.run_apply_fieldoffset import build_field_shifts

OUT=RUNS_ROOT / 'calibration/20261011_angular_field_e45/modes'
E43=RUNS_ROOT / 'calibration/20261010_mla_holdouts_e43'
E41=RUNS_ROOT / 'calibration/20261010_mla_components_e41'
DATES=("20251031","20251222","20260524","20260526","20260526_2")
SCHEMES=("index5","depth3","fov3")
MODES=("linear","quadratic_added","remaining")
PROTOCOL=dict(
    model="Frozen E43/E41 ideal_current 55training splits,8side-view2D3x4 endpoint fields; side-center=(A/Z+C)*uv_xy+field(sideXY)",
    angular_domain="Original core9 cardinal±1/±2, center omitted; UV storedvu and convertedxy by reversing columns",
    spatial_queries="31x41 fixed normalizedFOV points rounded to native LFpixel XY0; same queries for all views/folds of a dataset",
    primary_support="Intersection of all11training splits x8side-view convex hulls, from frozen E41 observed side corner XY. No test residual or scene-score selection.",
    full_FOV="Same full1271queries retained as extrapolation diagnostic, not guaranteed training-supported",
    gauge="Subtract exactly one spatially constant isotropic uv mode g=mean_query(trace(pinv(U)F)/2), add g toC. Never remove per-view means or spatially varying linear fields.",
    raw_projection="Unweighted orthogonal projections of raw2Dfield ontoU=[ux,uy],Q=[ux,uy,ux^2,uy^2]. ReportL,PQ-L,F-PQ and exact energy decomposition.",
    perstep_projection="Independently project F/r ontoU/r,Q/r with r=norm(uv). Equivalent to1/r^2-weighted rawfield projection. Orthogonality/energy only within this metric, not posthoc normalization of raw projections.",
    RMS="sqrt(mean over views/spatial queries of dx^2+dy^2)), native LFpixels or native LFpixels/angularstep, not RAWsensorpixels/mm",
    parity="For eachaxis ands=1,2: odd=(F(+s)-F(-s))/2,even=(F(+s)+F(-s))/2. Oddcontrast=O2/2-O1; evenquadraticcontrast=E2/2-2E1, bothpx/step.",
    stability="Agreement of overlapping training models, not independent test accuracy or measured optical variation; withinprotocol folds and meanprotocol differences reported separately",
    unidentifiable="ux*uy is zero on all core9 sideviews. Mixedangular terms/full2Dangular behavior cannot be measured. ConstantC/uv-field gauge is not an independent optical event.",
    hardware="1031/1222 same user-confirmedcamera/MLA/mainlens but mirror/scanning/flip and board conditions differ.0524oldsmall-sensor;0526/_2same65MPcameraMLA25/50mmnominaldifferentlenses.0319not included in scene analysis.",
)


def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,Path):return str(x.resolve())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x


def dump(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(clean(obj),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")


def write_csv(p,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(clean(rows))


def rms(v):return float(np.sqrt(np.mean(np.sum(np.asarray(v)**2,axis=-1))))


def correlation(a,b):
    a=np.asarray(a).ravel();b=np.asarray(b).ravel()
    if np.std(a)<1e-14 or np.std(b)<1e-14:return np.nan
    return float(np.corrcoef(a,b)[0,1])


def load_checker_points(dataset):
    groups=json.loads((E43/dataset/"groups_prefit.json").read_text(encoding="utf8"))
    centers=[];sides=[];valid=[];keys=[];sources=[];uv=None;hw=None
    for frame in groups["descriptors"]:
        key=frame["key"];group,stem=key.rsplit("/",1)
        path=E41/"scene"/dataset/group/(stem+"_observations.npz")
        with np.load(path,allow_pickle=False) as p:
            names=p["variants"].astype(str).tolist();vi=names.index("ideal_current")
            u=p["uv_vu"];center=int(np.flatnonzero(np.all(u==0,axis=1))[0]);si=np.flatnonzero(np.any(u!=0,axis=1))
            if uv is None:uv=u[si].copy();hw=p["image_shape_hw"].copy()
            elif not np.array_equal(uv,u[si]) or not np.array_equal(hw,p["image_shape_hw"]):raise ValueError("Frozen checker UV/image domain changed")
            centers.append(p["corner_xy"][vi,center].copy());sides.append(p["corner_xy"][vi,si].copy())
            valid.append((p["corner_valid"][vi,si]&p["corner_valid"][vi,center][None]).copy())
            keys.extend([key]*len(centers[-1]));sources.append(str(path))
    return dict(center=np.concatenate(centers),side=np.concatenate(sides,axis=1),valid=np.concatenate(valid,axis=1),
                point_keys=np.array(keys),uv_vu=uv,hw=hw,sources=sources)


def load_fits(dataset,points):
    fits=[]
    for scheme in SCHEMES:
        for folder in sorted((E43/dataset/scheme).glob("fold*"),key=lambda p:int(p.name[4:])):
            path=folder/"fits.npz";info=json.loads((folder/"fit_info.json").read_text(encoding="utf8"))
            with np.load(path,allow_pickle=False) as p:
                mask=p["train_point_mask"].copy();uv=p["uv_vu"].copy();field=p["field__field"].copy()
                if len(mask)!=len(points["point_keys"]) or not np.array_equal(uv,points["uv_vu"]):raise ValueError("E43 train mask/UV source mismatch")
                if field.shape!=(8,2,3,4):raise ValueError("Unexpected frozen field complexity")
                if np.any(mask&~np.isin(points["point_keys"],info["train_keys"])):raise ValueError("Training mask point/frame binding mismatch")
                if int(mask.sum())!=info["train_common_corners"]:raise ValueError("Training source counts mismatch")
                fits.append(dict(dataset=dataset,protocol=scheme,fold=int(folder.name[4:]),field=field,
                                 A=float(p["field__A"]),C=float(p["field__C"]),train_mask=mask,info=info,path=str(path)))
    if len(fits)!=11:raise ValueError("Expected11frozenfit splits")
    return fits


def queries_and_support(points,fits):
    h,w=points["hw"]
    xx,yy=np.meshgrid(np.rint(np.linspace(0,w-1,41)),np.rint(np.linspace(0,h-1,31)),indexing="xy")
    xy=np.c_[xx.ravel(),yy.ravel()]
    common=np.ones(len(xy),bool);support=[]
    for f in fits:
        own=np.ones(len(xy),bool);counts=[]
        for vi in range(8):
            mask=f["train_mask"]&points["valid"][vi]&np.isfinite(points["side"][vi]).all(1)
            coords=points["side"][vi,mask]
            hull=ConvexHull(coords)
            inside=np.max(xy@hull.equations[:,:2].T+hull.equations[:,2],axis=1)<=1e-8
            own &= inside;counts.append(int(mask.sum()))
        common &= own
        support.append(dict(protocol=f["protocol"],fold=f["fold"],train_side_points_per_view=counts,
                            full_query_count=len(xy),all8view_train_hull_query_count=int(own.sum())))
    return xy,common,support


def gauge_align(field,C,uvxy,mask):
    field=np.asarray(field,float);uvxy=np.asarray(uvxy,float);C=float(C)
    beta=np.einsum("av,vpc->apc",np.linalg.pinv(uvxy),field)
    g=float(np.mean((beta[0,mask,0]+beta[1,mask,1])/2))
    aligned=field-g*uvxy[:,None,:]
    before=field+C*uvxy[:,None,:];after=aligned+(C+g)*uvxy[:,None,:]
    return aligned,C+g,g,float(np.max(abs(before-after)))


def decompose(field,uvxy,mask,metric):
    field=np.asarray(field,float);uvxy=np.asarray(uvxy,float)
    r=np.linalg.norm(uvxy,axis=1)
    scale=r if metric=="perstep" else np.ones(len(r))
    data=field[:,mask]/scale[:,None,None]
    U=uvxy/scale[:,None];Q=np.c_[uvxy,uvxy**2]/scale[:,None]
    linear=np.einsum("va,apc->vpc",U,np.einsum("av,vpc->apc",np.linalg.pinv(U),data))
    quadratic=np.einsum("va,apc->vpc",Q,np.einsum("av,vpc->apc",np.linalg.pinv(Q),data))
    modes=dict(linear=linear,quadratic_added=quadratic-linear,remaining=data-quadratic)
    total=float(np.mean(np.sum(data*data,axis=-1)))
    rows=[]
    for name,value in modes.items():
        energy=float(np.mean(np.sum(value*value,axis=-1)))
        rows.append(dict(mode=name,rms_native_px=rms(value) if metric=="raw" else None,
                         rms_native_px_per_step=rms(value) if metric=="perstep" else None,
                         angular_energy_fraction=energy/total if total>1e-28 else None))
    error=abs(sum(np.mean(np.sum(m*m,axis=-1)) for m in modes.values())-total)
    recon=float(np.max(abs(sum(modes.values())-data)))
    return modes,rows,dict(energy_identity_max_abs=float(error),reconstruction_max_abs=recon,total_rms=rms(data))


def parity(field,uvxy,mask):
    result=[]
    odd=[];even=[]
    for axis,name in ((0,"horizontal"),(1,"vertical")):
        o=[];e=[]
        for step in (1,2):
            target=np.zeros(2);target[axis]=step
            plus=int(np.flatnonzero(np.all(uvxy==target,axis=1))[0]);minus=int(np.flatnonzero(np.all(uvxy==-target,axis=1))[0])
            o.append((field[plus,mask]-field[minus,mask])/2);e.append((field[plus,mask]+field[minus,mask])/2)
            result.append(dict(axis=name,angular_step=step,query_count=int(mask.sum()),
                               odd_rms_native_px=rms(o[-1]),even_rms_native_px=rms(e[-1]),
                               odd_rms_native_px_per_step=rms(o[-1]/step),even_rms_native_px_per_step=rms(e[-1]/step)))
        result.append(dict(axis=name,angular_step="1vs2",query_count=int(mask.sum()),
                           odd_step_linearity_contrast_rms_native_px=rms(o[1]-2*o[0]),
                           odd_step_linearity_contrast_rms_native_px_per_step=rms(o[1]/2-o[0]),
                           even_quadratic_contrast_rms_native_px=rms(e[1]-4*e[0]),
                           even_quadratic_contrast_rms_native_px_per_step=rms(e[1]/2-2*e[0]),
                           odd_step1_vs_step2_over2_correlation=correlation(o[0],o[1]/2),
                           even_step1_vs_step2_over4_correlation=correlation(e[0],e[1]/4)))
        odd.extend(o);even.extend(e)
    odd=np.array(odd);even=np.array(even);steps=np.array([1,2,1,2])[:,None,None]
    for metric,scale in (("raw",np.ones_like(steps)),("perstep",steps)):
        eo=float(np.mean(np.sum((odd/scale)**2,axis=-1)));ee=float(np.mean(np.sum((even/scale)**2,axis=-1)))
        result.append(dict(axis="both",angular_step="all_pairs",metric=metric,query_count=int(mask.sum()),
                           odd_rms=np.sqrt(eo),even_rms=np.sqrt(ee),odd_energy_fraction=eo/(eo+ee),even_energy_fraction=ee/(eo+ee)))
    return result


def production_annex(dataset,xy,points,common):
    cfg=load_config("configs.dataset_"+dataset);paths=field_asset_paths(cfg)
    mat=paths["asset_dir"]/"field_calibration_photometric.mat"
    if not mat.exists():mat=paths["calibration_mat"]
    data=load_field_calibration(cfg,mat)
    if data["uv_order"]!="vu" or data["offset_component_order"]!="xy" or data["block_axis_order"]!="xy":raise ValueError("Unbound production field axes")
    if not np.array_equal(data["image_size"],points["hw"]):raise ValueError("Production/current E43 image sizes differ")
    chosen=[]
    for uv in points["uv_vu"]:
        ids=np.flatnonzero(np.all(data["uv_offsets"]==uv,axis=1))
        if len(ids)!=1:raise ValueError("Production core9 UV identity unavailable/duplicate")
        chosen.append(int(ids[0]))
    # The production operation is independent per-view; selecting8planes
    # before interpolation is exactly selecting those8planes afterwards.
    subset=dict(data,fieldoffset=data["fieldoffset"][:,:,chosen,:])
    h,w=points["hw"]
    shift=build_field_shifts(subset,int(h),int(w),torch.device("cpu")).numpy()
    x=xy[:,0].astype(int);y=xy[:,1].astype(int)
    field=-shift[y,x].transpose(1,0,2).astype(float)
    uvxy=points["uv_vu"][:,::-1]
    aligned,_,g,_=gauge_align(field,0.,uvxy,common)
    rows=[]
    for metric in ("raw","perstep"):
        _,rr,err=decompose(aligned,uvxy,common,metric)
        rows.extend([dict(dataset=dataset,metric=metric,query_count=int(common.sum()),**r) for r in rr])
    return dict(dataset=dataset,path=str(mat),image_shape_hw=points["hw"],fieldoffset_shape=list(data["fieldoffset"].shape),
                core8_indices=chosen,uv_vu=points["uv_vu"],uv_order=data["uv_order"],offset_component_order=data["offset_component_order"],
                block_axis_order=data["block_axis_order"],source_field_sign="CanonicalF=-savedoffset; current MATLABfits side-center+offset tocurve",
                production_sampling="Actual build_field_shifts CPU float32; transpose blockXY->imageYX, bilinear align_corners=False; integer query pixels avoid a second interpolation",
                production_coordinate_boundary="Image warp queries input at outputXY-shift(outputXY). Here only the negative saved shift function is sampled at commonXY; no inverse warp/observed-side-coordinate equivalence is asserted.",
                curve_c_shape=list(data["c"].shape),curve_c_is_spatial_grid=bool(data["c"].size>1),removed_constant_isotropic_uv_gauge=g,
                metrics=rows,
                comparison_boundary="Stored whole-session photometric offset function, not training-fold result. Production spatial A/C and local C/field gauge can differ from E43 globalA/C; do not interpret linear energy/C as directly comparable physical accuracy. Quadratic/remaining angular components are invariant to any added spatialUVlinear function. Only8core sides analyzed; no mixedangular validation.")


def algebra_anchors():
    uv=np.array([[0,-2],[0,-1],[-2,0],[-1,0],[1,0],[2,0],[0,1],[0,2]],float)
    rng=np.random.default_rng(45);coeff=rng.normal(size=(2,20,2))
    linear=np.einsum("va,apc->vpc",uv,coeff)
    quadratic=linear+np.einsum("va,apc->vpc",uv**2,rng.normal(size=(2,20,2)))
    cubic=quadratic+np.einsum("va,apc->vpc",uv**3,rng.normal(size=(2,20,2)))
    mask=np.ones(20,bool);tests=[]
    for name,field in (("known_linear",linear),("known_quadratic",quadratic),("known_cubic",cubic)):
        for metric in ("raw","perstep"):
            m,r,e=decompose(field,uv,mask,metric)
            tests.append(dict(name=name,metric=metric,remaining_rms=rms(m["remaining"]),quadratic_added_rms=rms(m["quadratic_added"]),**e))
    aligned,C,g,err=gauge_align(cubic,3.7,uv,mask)
    other,C2,g2,err2=gauge_align(cubic-.63*uv[:,None,:],3.7+.63,uv,mask)
    gauge_error=float(np.max(abs(aligned-other)))
    if gauge_error>1e-12 or max(r["energy_identity_max_abs"] for r in tests)>1e-10:raise ValueError("Angular algebra anchor failed")
    if max(r["remaining_rms"] for r in tests if r["name"]!="known_cubic")>1e-11 or min(r["remaining_rms"] for r in tests if r["name"]=="known_cubic")<1e-3:
        raise ValueError("Known linear/quadratic/cubic discrimination anchor failed")
    # Mixed term exactly unavailable, not a tiny measured optical term.
    mixed=float(np.max(abs(uv[:,0]*uv[:,1])))
    return dict(projection_tests=tests,arbitrary_C_field_gauge_shift_invariance_max_abs=gauge_error,
                gauge_forward_preservation_max_abs=max(err,err2),mixed_uxuy_column_max_abs=mixed,
                linear_rank=int(np.linalg.matrix_rank(uv)),quadratic_rank=int(np.linalg.matrix_rank(np.c_[uv,uv**2])),
                mixed_augmented_rank=int(np.linalg.matrix_rank(np.c_[uv,uv**2,uv[:,0]*uv[:,1]])))


def stability(cache):
    rows=[];cross=[]
    for dataset in DATES:
      for domain in ("common_train_side_hull","full_FOV"):
       for metric in ("raw","perstep"):
        means={}
        for scheme in SCHEMES:
            selected=[r for r in cache if r["dataset"]==dataset and r["domain"]==domain and r["metric"]==metric and r["protocol"]==scheme]
            for mode in MODES:
                arrays=np.array([r["modes"][mode] for r in selected]);mean=arrays.mean(0)
                drift=arrays-mean;rr=[correlation(a,b) for a,b in itertools.combinations(arrays,2)];finite=[r for r in rr if np.isfinite(r)]
                rows.append(dict(dataset=dataset,domain=domain,metric=metric,protocol=scheme,mode=mode,fold_count=len(arrays),
                                 query_count=arrays.shape[-2],mean_pattern_rms=rms(mean),across_fold_drift_rms=rms(drift),
                                 drift_to_mean_pattern_ratio=rms(drift)/rms(mean) if rms(mean)>1e-14 else None,
                                 mean_pairwise_correlation=float(np.mean(finite)) if finite else None,
                                 min_pairwise_correlation=min(finite) if finite else None))
                means[scheme,mode]=mean
        for scheme in ("depth3","fov3"):
            for mode in MODES:
                a,b=means["index5",mode],means[scheme,mode]
                cross.append(dict(dataset=dataset,domain=domain,metric=metric,protocol=scheme,baseline_protocol="index5",mode=mode,
                                  mean_pattern_difference_rms=rms(b-a),mean_pattern_correlation=correlation(a,b)))
    return rows,cross


def crossfamily_support_annex(cache,datasets):
    """Existing fields only, common normalized-grid indices, no new fit."""
    mask=np.ones(1271,bool)
    uv=None
    for d in datasets:
        p=np.load(OUT/d["dataset"]/"query_support.npz")
        mask &= p["common_training_side_hull_mask"]
        if uv is None:uv=p["uv_vu"][:,::-1]
        elif not np.array_equal(uv,p["uv_vu"][:,::-1]):raise ValueError("Cross-dataset angular contract differs")
    rows=[]
    for r in cache:
        if r["domain"]!="full_FOV" or r["metric"]!="raw":continue
        field=sum(r["modes"].values())
        # Only a constant isotropicUV re-gauge for this new shared support.
        aligned,_,g,_=gauge_align(field,0.,uv,mask)
        for metric in ("raw","perstep"):
            _,rr,err=decompose(aligned,uv,mask,metric)
            rows.extend([dict(dataset=r["dataset"],protocol=r["protocol"],fold=r["fold"],metric=metric,
                              query_count=int(mask.sum()),total_rms=err["total_rms"],**m) for m in rr])
    np.save(OUT/"all5_normalized_FOV_common_query_mask.npy",mask)
    return dict(query_count=int(mask.sum()),rows=rows,
                boundary="Intersection of all5dataset training-hull masks at the same normalized31x41query indices; rounding to native pixels differs by<.5px. This is not matched physical rays across cameras/lenses/mirror/flip states. One constantUVgauge is recomputed on this support. No test scores/model selection.")


def plotting(mode_rows,stable,parity_rows,cache):
    fig,axes=plt.subplots(1,2,figsize=(12,4.3),layout="constrained")
    colors=("#386cb0","#fdc086","#beaed4")
    for ax,metric in zip(axes,("raw","perstep")):
        bottoms=np.zeros(5)
        for mode,color in zip(MODES,colors):
            vals=[np.mean([r["angular_energy_fraction"] for r in mode_rows if r["dataset"]==d and r["protocol"]=="index5" and r["domain"]=="common_train_side_hull" and r["metric"]==metric and r["mode"]==mode]) for d in DATES]
            ax.bar(np.arange(5),vals,bottom=bottoms,color=color,label=mode);bottoms+=vals
        ax.set_xticks(np.arange(5),[d[4:] for d in DATES]);ax.set_ylim(0,1);ax.set_title(metric+": index5 mean angular energy fractions");ax.set_ylabel("Fraction in shared query gauge")
    axes[-1].legend(fontsize=9,loc="lower center",bbox_to_anchor=(.5,-.25),ncol=3);fig.savefig(OUT/"angular_mode_energy.png",dpi=160,bbox_inches="tight");plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4.2),layout="constrained")
    for j,mode in enumerate(MODES):
        for scheme,mark in zip(SCHEMES,("o","^","s")):
            rr=[r for r in stable if r["mode"]==mode and r["metric"]=="perstep" and r["domain"]=="common_train_side_hull" and r["protocol"]==scheme]
            axes[j].scatter([r["mean_pattern_rms"] for r in rr],[r["across_fold_drift_rms"] for r in rr],label=scheme,marker=mark)
            for r in rr:axes[j].annotate(r["dataset"][4:],(r["mean_pattern_rms"],r["across_fold_drift_rms"]),fontsize=7,xytext=(3,3),textcoords="offset points")
        axes[j].set_title(mode);axes[j].set_xlabel("Mean pattern RMS (px/step)");axes[j].set_ylabel("Across-fold drift RMS (px/step)");axes[j].grid(alpha=.2)
    axes[-1].legend(fontsize=8);fig.savefig(OUT/"mode_fold_stability.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(5,3,figsize=(11,14),layout="constrained")
    for i,d in enumerate(DATES):
        selected=[r for r in cache if r["dataset"]==d and r["protocol"]=="index5" and r["domain"]=="full_FOV" and r["metric"]=="perstep"]
        for j,mode in enumerate(MODES):
            mean=np.mean([r["modes"][mode] for r in selected],axis=0)
            value=np.sqrt(np.mean(np.sum(mean*mean,axis=-1),axis=0)).reshape(31,41)
            im=axes[i,j].imshow(value,origin="upper",cmap="viridis",interpolation="nearest")
            if i==0:axes[i,j].set_title(mode+" RMS px/step")
            axes[i,j].set_ylabel(d+"\nnormalizedFOV row");axes[i,j].set_xlabel("normalizedFOV column")
            fig.colorbar(im,ax=axes[i,j],shrink=.7)
    fig.suptitle("Frozen E43 index5 mean field: fullFOV includes unsupported extrapolation")
    fig.savefig(OUT/"mode_spatial_maps.png",dpi=150);plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    mode_rows=[];parity_rows=[];cache=[];datasets=[];production=[];max_energy=0.;max_recon=0.;max_gauge=0.
    for dataset in DATES:
        points=load_checker_points(dataset);fits=load_fits(dataset,points);xy,common,support=queries_and_support(points,fits)
        if not common.any():raise ValueError("No shared training side hull query; do not silently replace the primary support")
        uvxy=points["uv_vu"][:,::-1]
        if np.any(uvxy[:,0]*uvxy[:,1]):raise ValueError("Declared core9 cardinal contract changed")
        folder=OUT/dataset;folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/"query_support.npz",query_xy0=xy,common_training_side_hull_mask=common,image_shape_hw=points["hw"],uv_vu=points["uv_vu"])
        gauge_rows=[]
        for fit in fits:
            query=np.broadcast_to(xy,(8,len(xy),2));raw=sample_field(fit["field"],query,points["hw"])
            aligned,C,g,ge=gauge_align(raw,fit["C"],uvxy,common);max_gauge=max(max_gauge,ge)
            gauge_rows.append(dict(protocol=fit["protocol"],fold=fit["fold"],source_C=fit["C"],shared_query_C=C,constant_isotropic_g=g,A=fit["A"],
                                   interpretation="Parameterization diagnostic only;Cdrift not independent optical change"))
            arrays=dict(source_field_at_queries=raw,shared_gauge_field_at_queries=aligned,uv_vu=points["uv_vu"],query_xy0=xy,common_mask=common)
            for domain,mask in (("common_train_side_hull",common),("full_FOV",np.ones(len(xy),bool))):
                for metric in ("raw","perstep"):
                    modes,rows,err=decompose(aligned,uvxy,mask,metric)
                    max_energy=max(max_energy,err["energy_identity_max_abs"]);max_recon=max(max_recon,err["reconstruction_max_abs"])
                    prefix=dict(dataset=dataset,protocol=fit["protocol"],fold=fit["fold"],domain=domain,metric=metric,query_count=int(mask.sum()),
                                total_rms_native_px=err["total_rms"] if metric=="raw" else None,
                                total_rms_native_px_per_step=err["total_rms"] if metric=="perstep" else None)
                    mode_rows.extend([dict(**prefix,**r) for r in rows]);cache.append(dict(**prefix,modes=modes))
                    for name,value in modes.items():arrays[domain+"__"+metric+"__"+name]=value
                parity_rows.extend([dict(dataset=dataset,protocol=fit["protocol"],fold=fit["fold"],domain=domain,**r) for r in parity(aligned,uvxy,mask)])
            np.savez_compressed(folder/(fit["protocol"]+"_fold"+str(fit["fold"])+".npz"),**arrays)
        prod=production_annex(dataset,xy,points,common);production.append(prod)
        datasets.append(dict(dataset=dataset,image_shape_hw=points["hw"],uv_vu=points["uv_vu"],checker_frames=len(points["sources"]),
                             source_checker_points=len(points["point_keys"]),source_checker_packet_paths=points["sources"],
                             source_fit_paths=[r["path"] for r in fits],fit_count=len(fits),full_query_count=len(xy),
                             common_all11split_all8side_train_hull_query_count=int(common.sum()),per_split_support=support,gauge_diagnostics=gauge_rows))
        print(json.dumps(dict(dataset=dataset,fits=len(fits),common_queries=int(common.sum()),full_queries=len(xy))),flush=True)
    stable,cross=stability(cache)
    anchors=algebra_anchors()
    anchors.update(actual_saved_fit_energy_identity_max_abs=max_energy,actual_saved_fit_reconstruction_max_abs=max_recon,
                   actual_C_field_gauge_forward_preservation_max_abs=max_gauge,
                   actual55fit_source_mask_frame_and_UV_identity_checks=True,
                   all_same_authoritative_core9_side_UV=True)
    write_csv(OUT/"mode_metrics.csv",mode_rows);write_csv(OUT/"odd_even_step.csv",parity_rows)
    write_csv(OUT/"fold_stability.csv",stable);write_csv(OUT/"cross_protocol_mean.csv",cross)
    write_csv(OUT/"production_saved_offset_modes.csv",[r for p in production for r in p["metrics"]])
    crossfamily=crossfamily_support_annex(cache,datasets)
    write_csv(OUT/"all5_common_normalized_FOV_modes.csv",crossfamily["rows"])
    summary=dict(protocol=PROTOCOL,datasets=datasets,total_frozen_split_fits=sum(d["fit_count"] for d in datasets),
                 numerical_anchors=anchors,mode_metrics=mode_rows,odd_even_step_metrics=parity_rows,
                 within_protocol_stability=stable,cross_protocol_mean_differences=cross,production_current_offset_annex=production,
                 all5_common_normalized_FOV_annex=crossfamily,
                 no_refit=True,no_test_score_model_selection=True,no_production_write=True)
    dump(OUT/"summary.json",summary);plotting(mode_rows,stable,parity_rows,cache)
    report(summary)


def report(s):
    lines=["# E45角域模式诊断", "", "只读取E43冻结E41 ideal的55个训练split拟合及142棋盘的原坐标；没有重拟主标定、读取测试分数选择模型或改生产。原场为8side×XY×3×4，角域十字±1/±2；所有量级是native LF pixel或pixel/angularstep，不是RAW像素、毫米或绝对精度。", "",
           "主支持是每批11训练split×8side原实测侧角点凸包的交集；fullFOV1271点另列为外推诊断。训练fold重叠，稳定性仅表示参数函数一致，不是独立统计检验。", "",
           "## 主支持与模式", "",
           "先用同一主查询范围统一唯一常数径向gauge：F→F−g·uv_xy，C→C+g。没有逐视角去均值，也没有删除空间变化的线性场。L=span[ux,uy]、Q新增span[ux²,uy²]、R=其余。raw等权投影与perstep(F/r、design/r)投影分别计算，各自能量正交；不能将raw投影再除step后宣称份额仍正交。", "",
           "| 批次 | 公共/1271查询 | index5 perstep总场RMS | L / Q新增 / 余项能量份额 | odd一步/两步contrast(px/step) | even二次contrast(px/step) |", "|---|---:|---:|---:|---:|---:|"]
    for d in s["datasets"]:
        date=d["dataset"]
        selected=[r for r in s["mode_metrics"] if r["dataset"]==date and r["protocol"]=="index5" and r["domain"]=="common_train_side_hull" and r["metric"]=="perstep"]
        frac=[np.mean([r["angular_energy_fraction"] for r in selected if r["mode"]==m]) for m in MODES]
        total=np.mean([r["total_rms_native_px_per_step"] for r in selected if r["mode"]=="linear"])
        parity_rows=[r for r in s["odd_even_step_metrics"] if r["dataset"]==date and r["protocol"]=="index5" and r["domain"]=="common_train_side_hull" and r["angular_step"]=="1vs2"]
        odd=np.sqrt(np.mean([r["odd_step_linearity_contrast_rms_native_px_per_step"]**2 for r in parity_rows]));even=np.sqrt(np.mean([r["even_quadratic_contrast_rms_native_px_per_step"]**2 for r in parity_rows]))
        lines.append(f"| {date} | {d['common_all11split_all8side_train_hull_query_count']} | {total:.4f} | "+" / ".join(f"{100*f:.1f}%" for f in frac)+f" | {odd:.4f} | {even:.4f} |")
    lines += ["", "表中份额是index5五个训练模型各自比例的等权平均，不是额外实测样本；odd/even contrast合并轴与fold的RMS。odd contrast=O2/2−O1，线性时为0；evencontrast=E2/2−2E1，纯二次时为0。非零只表明这些保存场不能完全压为对应角域模式，不直接定位物理像差/观察器/参考链机制。", "",
              "主支持每批不同，0526只119/1271个共同训练查询，尤其不能据此直接把其份额与_2作镜头优劣比较。另给五批共同归一FOV子集，重新在同一子集统一一个常数uv gauge；仍不是跨硬件匹配的物理射线：", "",
              "| 批次 | 所有五批共同归一FOV查询 | L / Q新增 / 余项(index5 perstep) | 主支持odd/even能量份额 |", "|---|---:|---:|---:|"]
    for d in s["datasets"]:
        date=d["dataset"];annex=s["all5_common_normalized_FOV_annex"]
        rr=[r for r in annex["rows"] if r["dataset"]==date and r["protocol"]=="index5" and r["metric"]=="perstep"]
        frac=[np.mean([r["angular_energy_fraction"] for r in rr if r["mode"]==m]) for m in MODES]
        pr=[r for r in s["odd_even_step_metrics"] if r["dataset"]==date and r["protocol"]=="index5" and r["domain"]=="common_train_side_hull" and r["angular_step"]=="all_pairs" and r["metric"]=="perstep"]
        odd=np.mean([r["odd_energy_fraction"] for r in pr]);even=np.mean([r["even_energy_fraction"] for r in pr])
        lines.append(f"| {date} | {annex['query_count']} | "+" / ".join(f"{100*f:.1f}%" for f in frac)+f" | {100*odd:.1f}% / {100*even:.1f}% |")
    lines += ["",
              "![能量分解](angular_mode_energy.png)", "",
              "## 跨训练折稳定性", "",
              "| 批次 | protocol | 线性mean/drift(px/step) | Q新增mean/drift | 余项mean/drift |", "|---|---|---:|---:|---:|"]
    for date in DATES:
        for scheme in SCHEMES:
            values=[next(r for r in s["within_protocol_stability"] if r["dataset"]==date and r["protocol"]==scheme and r["domain"]=="common_train_side_hull" and r["metric"]=="perstep" and r["mode"]==m) for m in MODES]
            lines.append(f"| {date} | {scheme} | "+" | ".join(f"{v['mean_pattern_rms']:.4f}/{v['across_fold_drift_rms']:.4f}" for v in values)+" |")
    lines += ["", "fold_stability.csv另给pairwise相关与drift/mean；cross_protocol_mean.csv比较depth3/fov3与index5均场。距离/视场训练组成会同时改变A/C/field；这些不是同一物理射线随距离发生变化的直接证据。", "",
              "![训练模型稳定性](mode_fold_stability.png)", "", "![完整视场模式图](mode_spatial_maps.png)", "",
              "## 不可辨识与生产旁表", "",
              "十字core9所有ux·uy=0，加入该列不会增加rank。不能检验mixedangular项、对角视角或完整二维角域；也不能由小余项确认一般光场严格线性。这里保留全二维XY分量，包括与角方向垂直的分量。", "",
              "现役优先photometric.mat，逐批验证vu/xy/blockXY、image_size和8个UV唯一映射。使用实际build_field_shifts的CPUfloat32、align_corners=False采样；原MATLAB模型是side-center+offset拟合curve，故为对齐符号取负offset。图像warp实际在outputXY处查询inputXY=outputXY−shift(outputXY)；本轨仅采样负shift函数，没有解逆warp，也不声称与E43 observed-sideXY残差函数逐点等价。这个对象是现役whole-session保存位移函数，并不与E43训练折或endpoint插值等价。production_saved_offset_modes.csv仅为同core8函数结构旁表，不给精度或新模型泛化排序。", "",
              "生产a/c常为每块空间网格，而E43是全局A/C，生产还有空间C/field的线性span分配自由度。因此不把两者线性能量或C漂移当独立光学变化；二次/余项对加任意空间uv线性场不敏感，但仍只是保存函数诊断。0526现役production只有1×1块，不能与E43的3×4空间复杂度混称同模型。", "",
              "硬件沿E44：1031/1222同用户确认的机身/MLA/主镜头但反射镜、扫描/无扫描处理和flip不同；0524旧小面阵，0526/_2同65MP机身MLA与25/50mm标称镜头；不是0524重装前后。0319没有进入这批场景分析。", "",
              "summary.json保存所有源路径、每批共同支持、55模型gauge、raw/perstep模式、奇偶/步长、稳定性、生产轴/符号绑定与代数锚点；每个新NPZ仅是既有场的查询/分解副本，不是可部署标定包。", ""]
    (OUT/"report.md").write_text("\n".join(lines),encoding="utf8")


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):main()
