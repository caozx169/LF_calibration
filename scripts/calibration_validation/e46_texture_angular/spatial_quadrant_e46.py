"""E46 actual 2D quadrant holdouts: frame AND all-training-view isolation.

Inherited encoded ideal/core9 and referenceZ/K/T are fixed. Underconstrained
bilinear fields are minimum-norm extrapolation diagnostics, never ranked as
identified spatial calibrations. Global poly2 is an explicit prior candidate.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT

import argparse
import csv
import gc
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from scipy.linalg import svd
from scipy.spatial import Delaunay,QhullError
from threadpoolctl import threadpool_limits

REPO=Path(__file__).resolve().parents[3]
import scripts.calibration_validation.common.mla_geometry_holdouts_e43 as inherited
import scripts.calibration_validation.common.texture_sl_corner_bridge as bridge
from algorithms.robust_linear import fast_robust_linear
from scripts.calibration_validation.common.flatfield_scene_e39 import dump,write_csv

ROOT=RUNS_ROOT / 'calibration/20261011_texture_angular_e46/spatial'
MODELS=("curve","bilinear3x4","poly2")
LABELS=("TL","TR","BL","BR")


def protocol():
    return dict(schema="E46_actual_2D_quadrant_v1",reference="E43 load_data: E41 encoded ideal_current/core9, source physical IDs, referenceZ/K/T frozen",
        quadrant="XY0 relative to actual[(W-1)/2,(H-1)/2]; ties go right/bottom. TL0/TR1/BL2/BR3; not board-center radius",
        source_groups="Baseline center-view board-corner coordinate median assigns whole source frame to one quadrant before fits",
        train="Only source frames outside heldout quadrant; E41 frozen common training qualifier; centerANDall8sideactualXY mustavoidheldoutquadrant",
        test="Only source frames assigned heldoutquadrant; only own-baseline centerXY inside thatquadrant; invalid pairs/reference retained in denominator",
        availability=">=3trainingframeswithqualifiedpoints AND>=100trainingpoints AND nonemptytest; no regrouping or fallback",
        models="Globalcurve D=A/Z+C; independent8view2D3x4bilinear+curve; independent8view2Dglobalpoly2+curve",
        poly2="basis[1,x,y,x^2,xy,y^2] at observedsideXY; x=2X/(W-1)-1,y=2Y/(H-1)-1, so actualimagecenter maps0; native pixel displacement. Not bilinear query",
        fitting="Same eligible training observations; componentwise softL1 scale.3, explicit shared GramIRLS; A storedmm*px/angularstep and C px/angularstep",
        rank="Direct train-column-L2-normalized SVD cutoff1e-10; raw Gram eigenvaluecutoff1e-10 also reported for bridge compatibility; C/field constant gauge1",
        qualification="Any unsupportedbilinearcontrolnode OR joint rank<parameters-1 => minimum-norm diagnostic only, excluded from validranking. Poly2 rankfullmodulogauge required for priorcandidate ranking, notphysicalvalidity",
        masks="ownpositiveinverse; all3commonpositiveinverse includingbilineardiagnostic; curve_poly2commonpositiveinverse forqualifiedmodelcomparison. No largepositiveZ/error clipping",
        coverage="Frame and point counts/depthranges/centerhull/3x4spatialblocks and perviewbilinearnodeweights; alltrainingobservations prohibitedfromheldoutquadrant",
        boundary="Conditionalreferencechain; inheritednominalboard andsource-boundSL notindependenttruth. Poly2 extrapolationprior notopticalcertification. Hardware andinstallationbranches separate",
        original_or_production_writes=False,RAW_reextraction=False,new_model_inference=False)


def quadrant(xy,hw):
    h,w=hw;origin=np.array([(w-1)/2,(h-1)/2])
    result=(xy[...,0]>=origin[0]).astype(int)+2*(xy[...,1]>=origin[1]).astype(int)
    return np.where(np.isfinite(xy).all(-1),result,-1)


def poly_basis(xy,hw):
    h,w=hw;x=2*np.asarray(xy)[...,0]/(w-1)-1;y=2*np.asarray(xy)[...,1]/(h-1)-1
    return np.stack((np.ones_like(x),x,y,x*x,x*y,y*y),-1)


def model_design(packet,mask,model):
    vi,pi=np.nonzero(bridge._valid_pairs(packet,mask))
    uv=packet["uv_vu"][:,::-1]
    basis=None;node=None
    if model=="poly2":basis=poly_basis(packet["side_xy"][vi,pi],packet["image_shape_hw"]);nfield=6
    elif model=="bilinear3x4":node,basis,inside=bridge._bilinear_basis(packet["side_xy"][vi,pi],packet["image_shape_hw"],(3,4));nfield=12
    elif model=="curve":nfield=0
    else:raise ValueError(model)
    rows=[];cols=[];values=[]
    for c in range(2):
        rr=2*np.arange(len(vi))+c
        rows.extend((rr,rr));cols.extend((np.zeros(len(rr),int),np.ones(len(rr),int)))
        values.extend((uv[vi,c]*1000/packet["depth_mm"][pi],uv[vi,c]))
        if nfield:
            for k in range(basis.shape[1]):
                rows.append(rr);cols.append(2+(vi*2+c)*nfield+(node[:,k] if node is not None else k));values.append(basis[:,k])
    x=sparse.coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(len(vi)*2,2+8*2*nfield)).tocsr()
    x.eliminate_zeros()
    target=(packet["side_xy"]-packet["center_xy"][None])[vi,pi].reshape(-1)
    return x,target,vi,pi


def rank_information(x,gauge):
    norms=np.sqrt(np.asarray(x.power(2).sum(0)).ravel());scale=np.where(norms>0,norms,1.)
    ss=svd(x.multiply(1/scale).toarray(),compute_uv=False,check_finite=False)
    normalized_rank=int(np.sum(ss>ss[0]*1e-10)) if len(ss) else 0
    gram=(x.T@x).toarray();eig=np.maximum(np.linalg.eigvalsh(gram),0.)
    raw_rank=int(np.sum(eig>eig[-1]*1e-10)) if len(eig) else 0
    return dict(parameters=x.shape[1],normalized_svd_rank=normalized_rank,expected_gauge_dimension=gauge,
        additional_normalized_null_dimensions=max(0,x.shape[1]-normalized_rank-gauge),zero_columns=int(np.sum(norms==0)),
        raw_gram_rank_cutoff1e10=raw_rank,normalized_singular_values=ss,train_column_L2=norms,
        rank_relative_singular_cutoff=1e-10,raw_relative_eigenvalue_cutoff=1e-10,
        ranking_qualified=bool(normalized_rank==x.shape[1]-gauge),no_physical_identifiability_inference=True)


def query_poly(coeff,side,hw):
    return np.einsum('vpn,vcn->vpc',poly_basis(side,hw),coeff)


def fit_poly(packet,train):
    x,target,vi,pi=model_design(packet,train,"poly2")
    theta,diagnostics=fast_robust_linear(x,target)
    coef=theta[2:].reshape(8,2,6);uv=packet["uv_vu"][:,::-1]
    before=query_poly(coef,packet["side_xy"],packet["image_shape_hw"])
    projected=np.sum(before[vi,pi]*uv[vi],axis=1)/np.sum(uv[vi]**2,axis=1)
    gauge=float(np.mean(projected));C=float(theta[1]+gauge)
    coef[:,:,0]-=gauge*uv
    after=query_poly(coef,packet["side_xy"],packet["image_shape_hw"])
    diagnostics.update(gauge_prediction_max_difference_px=float(np.max(abs(theta[1]*uv[vi]+before[vi,pi]-C*uv[vi]-after[vi,pi]))),
        field_sample_location="observedsideXY0",field_basis="globalpoly2[1,x,y,x²,xy,y²], centerednormalizednativeimageXY")
    return dict(A=float(theta[0]*1000),C=C,poly_coeff=coef,fit_diagnostics=diagnostics)


def poly_geometry(record,fit):
    uv=np.asarray(record["uv_vu"],float)[:,::-1];norm=np.linalg.norm(uv,axis=1)
    corrected=record["side_xy"]-record["center_xy"][None]-query_poly(fit["poly_coeff"],record["side_xy"],record["image_shape_hw"])
    d=np.sum(corrected*uv[:,None],axis=-1)/(norm**2)[:,None]
    with np.errstate(invalid="ignore",divide="ignore"):
        predicted=fit["A"]/(np.mean(d,axis=0)-fit["C"])
        residual=corrected-(fit["A"]/record["depth_mm"]+fit["C"])[None,:,None]*uv[:,None]
    cross=np.stack((-uv[:,1],uv[:,0]),axis=-1)/norm[:,None]
    transverse=np.sum(corrected*cross[:,None],axis=-1)/norm[:,None]
    return dict(predicted_depth_mm=predicted,inverse_valid=np.isfinite(predicted)&(predicted>0),D_per_view=d,
        residual_native_xy=residual,residual_per_step_xy=residual/norm[:,None,None],transverse_per_step=transverse)


def inventory_case(dataset,q,packet,common,checkers,keys):
    hw=packet["image_shape_hw"];frameq={r["key"]:int(quadrant(np.median(r["center_xy"][np.isfinite(r["center_xy"]).all(1)],axis=0),hw)) for r in checkers}
    frame_index=packet["corner_frame_index"];frame_quad=np.array([frameq[keys[int(i)]] for i in frame_index])
    centerq=quadrant(packet["center_xy"],hw);sideq=quadrant(packet["side_xy"],hw)
    geometry_valid=np.all(bridge._valid_pairs(packet,np.ones(len(common),bool)),axis=0)
    train=common&geometry_valid&(frame_quad!=q)&(centerq!=q)&np.all(sideq!=q,axis=0)
    test=geometry_valid&(frame_quad==q)&(centerq==q)
    source_train=[k for k in keys if frameq[k]!=q];source_test=[k for k in keys if frameq[k]==q]
    ntrainframes=len(np.unique(frame_index[train]));ntestframes=len(np.unique(frame_index[test]))
    available=bool(ntrainframes>=3 and train.sum()>=100 and test.any())
    support,hull=inherited.support_data(packet,train) if train.any() else ({},None)
    outside=np.zeros(len(common),bool)
    if hull is not None:outside[test]=hull.find_simplex(packet["center_xy"][test])<0
    z=packet["depth_mm"];lo=float(z[train].min()) if train.any() else None;hi=float(z[train].max()) if train.any() else None
    zoutside=test&((z<lo)|(z>hi)) if train.any() else np.zeros(len(common),bool)
    ranks={};node_weights=np.zeros((8,12))
    if train.sum()>=2:
        for model in MODELS:
            x,_,vi,pi=model_design(packet,train,model);ranks[model]=rank_information(x,0 if model=="curve" else 1)
            if model=="bilinear3x4":
                node,weight,_=bridge._bilinear_basis(packet["side_xy"][vi,pi],hw,(3,4))
                for k in range(4):np.add.at(node_weights,(vi,node[:,k]),weight[:,k])
                ranks[model]["unsupported_view_nodes"]=int(np.sum(node_weights==0))
                ranks[model]["ranking_qualified"] &= bool(np.all(node_weights>0))
    info=dict(dataset=dataset,quadrant=q,quadrant_label=LABELS[q],source_train_frames=len(source_train),source_test_frames=len(source_test),
        train_frames_with_points=ntrainframes,test_frames_with_points=ntestframes,train_points=int(train.sum()),test_points=int(test.sum()),
        source_train_keys=source_train,source_test_keys=source_test,frame_quadrants=frameq,executable=available,
        status="executable" if available else "insufficient_emptytest_or_lt3trainframes_or_lt100trainpoints",
        train_Z_range_mm=[lo,hi] if train.any() else None,test_Z_range_mm=[float(z[test].min()),float(z[test].max())] if test.any() else None,
        test_Z_outside_training_points=int(zoutside.sum()),test_center_outside_training_hull_points=int(outside.sum()) if hull is not None else None,
        training_observations_in_heldout_quadrant=int(np.sum(centerq[train]==q)+np.sum(sideq[:,train]==q)),
        train_test_source_overlap=sorted(set(source_train)&set(source_test)),training_support=support,
        field_node_support_weights=node_weights.reshape(8,3,4),model_rank=ranks,
        scope="Fixedreferencechain; source-boundSL not externaltruth; hardware-specific qualification, no generalspatial-calibration failure claim")
    return info,train,test,hull


def score_case(out,info,packet,train,test,checkers,fits):
    q=info["quadrant"];hw=packet["image_shape_hw"];rows=[];coverage=[]
    for record in checkers:
        if record["key"] not in info["source_test_keys"]:continue
        requested=quadrant(record["center_xy"],hw)==q
        observed=np.all(bridge._valid_pairs(record,requested),axis=0)
        values={m:(poly_geometry(record,fit) if m=="poly2" else inherited.e40.geometry(record,fit)) for m,fit in fits.items()}
        allcommon=observed&np.logical_and.reduce([v["inverse_valid"] for v in values.values()])
        qualifiedcommon=observed&values["curve"]["inverse_valid"]&values["poly2"]["inverse_valid"]
        for m,value in values.items():
            for domain,mask in (("own_positive_inverse",observed&value["inverse_valid"]),
                                ("all3_common_positive_inverse_diagnostic",allcommon),
                                ("curve_poly2_common_positive_inverse",qualifiedcommon&value["inverse_valid"])):
                metrics=inherited.e40.score_geometry(value,record["depth_mm"],observed,mask)
                pred=value["predicted_depth_mm"];error=pred[mask]-record["depth_mm"][mask]
                rows.append(dict(dataset=info["dataset"],quadrant=q,quadrant_label=LABELS[q],key=record["key"],model=m,depth_support=domain,
                    ranking_qualified=info["model_rank"][m]["ranking_qualified"],
                    interpretation="qualified_model_or_extrapolationprior" if info["model_rank"][m]["ranking_qualified"] else "minimum_norm_extrapolation_diagnostic_not_ranked",
                    requested_points=int(requested.sum()),eligible_points=int(observed.sum()),inverse_failures=int(np.sum(observed&~value["inverse_valid"])),
                    maximum_positive_prediction_mm=float(np.max(pred[mask])) if mask.any() else None,
                    maximum_absolute_error_mm=float(np.max(abs(error))) if len(error) else None,
                    absolute_error_p95_mm=float(np.percentile(abs(error),95)) if len(error) else None,**metrics))
        details=out/"details"/record["key"].rsplit("/",1)[0]/(record["key"].rsplit("/",1)[1]+".npz")
        details.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(details,models=np.array(MODELS),physical_index=record["physical_index"],reference_Z_mm=record["depth_mm"],
            center_xy0=record["center_xy"],requested_mask=requested,observation_mask=observed,
            all3_common_positive_inverse=allcommon,curve_poly2_common_positive_inverse=qualifiedcommon,
            predicted_depth_mm=np.stack([values[m]["predicted_depth_mm"] for m in MODELS]),
            inverse_valid=np.stack([values[m]["inverse_valid"] for m in MODELS]),
            D_per_view=np.stack([values[m]["D_per_view"] for m in MODELS]))
        coverage.append(dict(dataset=info["dataset"],quadrant=q,key=record["key"],source_frame_corners=len(requested),
            requested_points=int(requested.sum()),eligible_points=int(observed.sum()),
            unclassifiable_center_points=int(np.sum(quadrant(record["center_xy"],hw)<0)),
            all3_common_positive_inverse_points=int(allcommon.sum()),curve_poly2_common_positive_inverse_points=int(qualifiedcommon.sum())))
    return rows,coverage


def summarize(rows):
    result=[]
    for dataset,q,model,domain in sorted({(r["dataset"],r["quadrant"],r["model"],r["depth_support"]) for r in rows}):
        rr=[r for r in rows if (r["dataset"],r["quadrant"],r["model"],r["depth_support"])==(dataset,q,model,domain)]
        record=dict(dataset=dataset,quadrant=q,quadrant_label=LABELS[q],model=model,depth_support=domain,
            ranking_qualified=rr[0]["ranking_qualified"],heldout_source_frames=len(rr),scored_frames=sum(r["mae_mm"] is not None for r in rr),
            zero_depth_support_frames=[r["key"] for r in rr if not r["n_depth_points"]],requested_points=sum(r["requested_points"] for r in rr),
            eligible_points=sum(r["eligible_points"] for r in rr),scored_points=sum(r["n_depth_points"] for r in rr),inverse_failures=sum(r["inverse_failures"] for r in rr),
            maximum_positive_prediction_mm=max((r["maximum_positive_prediction_mm"] for r in rr if r["maximum_positive_prediction_mm"] is not None),default=None),
            maximum_absolute_error_mm=max((r["maximum_absolute_error_mm"] for r in rr if r["maximum_absolute_error_mm"] is not None),default=None))
        for metric in ("mae_mm","bias_mm","forward_component_rms_native_px","forward_component_rms_px_per_step","transverse_rms_px_per_step","median_view_MAD_px_per_step"):
            values=[r[metric] for r in rr if r[metric] is not None];record[metric]=float(np.mean(values)) if values else None
        result.append(record)
    return result


def export_inventory(root,summary):
    flat=[];ranks=[];nodes=[]
    for item in summary["qualification"]:
        identity={k:item[k] for k in ("dataset","quadrant","quadrant_label")}
        flat.append(dict(identity,**{k:item[k] for k in ("source_train_frames","source_test_frames","train_frames_with_points",
            "test_frames_with_points","train_points","test_points","executable","status","test_Z_outside_training_points",
            "test_center_outside_training_hull_points","training_observations_in_heldout_quadrant")}))
        for model,rank in item["model_rank"].items():
            ranks.append(dict(identity,model=model,**{k:rank[k] for k in ("parameters","normalized_svd_rank","expected_gauge_dimension",
                "additional_normalized_null_dimensions","zero_columns","raw_gram_rank_cutoff1e10","ranking_qualified")},
                unsupported_view_nodes=rank.get("unsupported_view_nodes")))
        weights=np.asarray(item["field_node_support_weights"])
        for v,row,col in np.ndindex(weights.shape):
            nodes.append(dict(identity,view_index=v,control_row=row,control_col=col,training_basis_weight=float(weights[v,row,col])))
    write_csv(root/"qualification.csv",flat);write_csv(root/"model_rank.csv",ranks);write_csv(root/"bilinear_node_support.csv",nodes)


def mathematical_anchors():
    rng=np.random.default_rng(4600);n=120;uv=np.array([[-2,0],[-1,0],[0,-2],[0,-1],[0,1],[0,2],[1,0],[2,0]],float)
    center=rng.uniform([10,10],[1010,750],(n,2));z=rng.uniform(700,2200,n)
    side=np.repeat(center[None],8,0);coeff=rng.normal(scale=.02,size=(8,2,6));A=-2100.;C=2.
    for _ in range(8):side=center[None]+(A/z+C)[None,:,None]*uv[:,::-1,None].transpose(0,2,1)+query_poly(coeff,side,(768,1024))
    record=dict(center_xy=center,side_xy=side,depth_mm=z,uv_vu=uv,valid=np.ones((8,n),bool),image_shape_hw=np.array([768,1024]))
    x,target,_,_=model_design(record,np.ones(n,bool),"poly2")
    expected=np.r_[A/1000,C,coeff.reshape(-1)]
    fit=fit_poly(record,np.ones(n,bool));value=poly_geometry(record,fit)
    contract=dict(poly_design_vs_direct_native_px=float(np.max(abs(x@expected-target))),
        known_poly_positive_Z_max_error_mm=float(np.max(abs(value["predicted_depth_mm"]-z))),
        fitted_poly_forward_max_native_px=float(np.max(abs(value["residual_native_xy"]))),
        center_maps_to_zero_max=float(np.max(abs(poly_basis(np.array([[(1024-1)/2,(768-1)/2]]),(768,1024))[0,1:]))),
        gauge_prediction_max_native_px=fit["fit_diagnostics"]["gauge_prediction_max_difference_px"])
    contract["status"]="passed" if contract["poly_design_vs_direct_native_px"]<1e-9 and contract["known_poly_positive_Z_max_error_mm"]<.001 and contract["fitted_poly_forward_max_native_px"]<1e-6 and contract["center_maps_to_zero_max"]==0 else "failed"
    return contract


def run(args):
    threadpool_limits(1);bridge._robust_linear=fast_robust_linear;args.root.mkdir(parents=True,exist_ok=True)
    frozen=protocol();path=args.root/"protocol.json"
    if path.exists() and inherited.e40.load(path)!=frozen:raise ValueError("Frozen protocol differs")
    if not path.exists():dump(path,frozen)
    anchor=mathematical_anchors();dump(args.root/"mathematical_anchors.json",anchor)
    if anchor["status"]!="passed":raise RuntimeError("Poly2 geometry/unit anchors failed")
    inventories=[];rows=[];coverages=[];failures=[];cache={};cases=[]
    for dataset in args.datasets:
        packet,common,_,checkers,keys,_=inherited.load_data(dataset)
        cache[dataset]=(packet,checkers)
        for q in range(4):
            info,train,test,_=inventory_case(dataset,q,packet,common,checkers,keys)
            out=args.root/dataset/LABELS[q];out.mkdir(parents=True,exist_ok=True)
            dump(out/"qualification_before_fit.json",info)
            np.savez_compressed(out/"source_masks.npz",train_point_mask=train,test_point_mask=test,reference_Z_mm=packet["depth_mm"],
                center_xy0=packet["center_xy"],side_xy0=packet["side_xy"],corner_frame_index=packet["corner_frame_index"],source_keys=np.array(keys))
            inventories.append(info)
            cases.append((dataset,q,train,test))
            print("E46 qualification",dataset,LABELS[q],"train",int(train.sum()),"test",int(test.sum()),
                "bilinear_rank",info["model_rank"].get("bilinear3x4",{}).get("normalized_svd_rank"),
                "poly_rank",info["model_rank"].get("poly2",{}).get("normalized_svd_rank"),flush=True)
    dump(args.root/"qualification_inventory_before_all_fits.json",dict(cases=inventories,
        executable_cases=sum(r["executable"] for r in inventories),complete_before_fitting=True))
    # The full coverage/rank inventory is on disk before fitting any real data.
    for info,(dataset,q,train,test) in zip(inventories,cases):
        if not info["executable"]:continue
        packet,checkers=cache[dataset];out=args.root/dataset/LABELS[q]
        try:
            curve=bridge.fit_global_curve(packet,train)
            curve["field"]=np.zeros((8,2,3,4))
            fits=dict(curve=curve,bilinear3x4=bridge.fit_corner_calibration(packet,train,grid_hw=(3,4),field_mode="vector"),poly2=fit_poly(packet,train))
        except Exception as exc:
            failures.append(dict(dataset=dataset,quadrant=q,error=repr(exc),action="No fallback, failed qualifiedcase retained"));continue
        saved={}
        for model,fit in fits.items():
            saved[model+"__A"]=fit["A"];saved[model+"__C"]=fit["C"]
            saved[model+"__"+("poly_coeff" if model=="poly2" else "field")]=fit["poly_coeff"] if model=="poly2" else fit["field"]
        np.savez_compressed(out/"fits.npz",**saved)
        dump(out/"fit_info.json",dict(dataset=dataset,quadrant=q,train_keys=info["source_train_keys"],test_keys=info["source_test_keys"],
            model_diagnostics={m:f["fit_diagnostics"] for m,f in fits.items()},reference_frozen=True,no_test_quadrant_observations_in_fit=True))
        rr,cc=score_case(out,info,packet,train,test,checkers,fits);rows.extend(rr);coverages.extend(cc)
        write_csv(out/"per_frame.csv",rr);write_csv(out/"coverage.csv",cc)
        print("E46 fitted",dataset,LABELS[q],"heldoutframes",len(cc),flush=True)
    del cache;gc.collect()
    write_csv(args.root/"per_frame.csv",rows);write_csv(args.root/"coverage.csv",coverages)
    result=summarize(rows);write_csv(args.root/"results.csv",result)
    final=dict(protocol=frozen,qualification=inventories,results=result,fit_failures=failures,
        executable_cases=sum(r["executable"] for r in inventories),requested_cases=len(inventories),
        actual_scored_cases=len({(r["dataset"],r["quadrant"]) for r in rows}),
        statistical_unit="Frame means perquadrant; sourceframes/physicaltestpoints do not repeat acrossquadrants; no corner/UV independent p-values",
        original_or_production_writes=False)
    dump(args.root/"summary.json",final);export_inventory(args.root,final)
    validate(args);plot(args.root,result)


def validate(args):
    threadpool_limits(1);summary=inherited.e40.load(args.root/"summary.json")
    rows=[]
    with (args.root/"per_frame.csv").open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    maxima=dict(Z_MAE_mm=0.,bias_mm=0.,native_forward_px=0.,D_px_perstep=0.,predicted_Z_mm=0.)
    counts=0;leaks=0;duplicate=0;checked=0;unique_points=set()
    for ds in args.datasets:
        packet,common,_,checkers,keys,_=inherited.load_data(ds);recordmap={r["key"]:r for r in checkers}
        for q in range(4):
            out=args.root/ds/LABELS[q];info=inherited.e40.load(out/"qualification_before_fit.json")
            with np.load(out/"source_masks.npz",allow_pickle=False) as p:
                train=p["train_point_mask"];test=p["test_point_mask"]
                cq=quadrant(p["center_xy0"],packet["image_shape_hw"]);sq=quadrant(p["side_xy0"],packet["image_shape_hw"])
                leaks+=int(np.sum(cq[train]==q)+np.sum(sq[:,train]==q))
                train_frames=set(packet["corner_frame_index"][train].tolist());test_frames=set(packet["corner_frame_index"][test].tolist())
                leaks+=len(train_frames&test_frames)
                for pi in np.flatnonzero(test):
                    tag=(ds,int(pi));duplicate+=int(tag in unique_points);unique_points.add(tag)
                counts+=int(train.sum()!=info["train_points"] or test.sum()!=info["test_points"])
                frameq=np.array([info["frame_quadrants"][keys[int(i)]] for i in packet["corner_frame_index"]])
                actual_cq=quadrant(packet["center_xy"],packet["image_shape_hw"]);actual_sq=quadrant(packet["side_xy"],packet["image_shape_hw"])
                valid=np.all(bridge._valid_pairs(packet,np.ones(len(common),bool)),axis=0)
                expected_train=common&valid&(frameq!=q)&(actual_cq!=q)&np.all(actual_sq!=q,axis=0)
                expected_test=valid&(frameq==q)&(actual_cq==q)
                counts+=int(not np.array_equal(train,expected_train) or not np.array_equal(test,expected_test))
                counts+=int(not np.array_equal(p["center_xy0"],packet["center_xy"],equal_nan=True) or
                    not np.array_equal(p["side_xy0"],packet["side_xy"],equal_nan=True) or not np.array_equal(p["reference_Z_mm"],packet["depth_mm"]))
            if not info["executable"] or not (out/"fits.npz").exists():continue
            with np.load(out/"fits.npz",allow_pickle=False) as p:
                fits={m:dict(A=float(p[m+"__A"]),C=float(p[m+"__C"]),**({"poly_coeff":p[m+"__poly_coeff"].copy()} if m=="poly2" else {"field":p[m+"__field"].copy()})) for m in MODELS}
            for path in (out/"details").glob("*/*.npz"):
                key=path.parent.name+"/"+path.stem;record=recordmap[key]
                rr=[r for r in rows if r["dataset"]==ds and int(r["quadrant"])==q and r["key"]==key]
                with np.load(path,allow_pickle=False) as p:
                    obs=p["observation_mask"];expected=quadrant(record["center_xy"],packet["image_shape_hw"])==q
                    counts+=int(not np.array_equal(expected,p["requested_mask"]) or not np.array_equal(p["physical_index"],record["physical_index"]) or not np.array_equal(p["reference_Z_mm"],record["depth_mm"]))
                    counts+=int(not np.array_equal(obs,np.all(bridge._valid_pairs(record,expected),axis=0)))
                    values={m:poly_geometry(record,fits[m]) if m=="poly2" else inherited.e40.geometry(record,fits[m]) for m in MODELS}
                    allcommon=obs&np.logical_and.reduce([v["inverse_valid"] for v in values.values()])
                    paircommon=obs&values["curve"]["inverse_valid"]&values["poly2"]["inverse_valid"]
                    counts+=int(not np.array_equal(allcommon,p["all3_common_positive_inverse"]) or not np.array_equal(paircommon,p["curve_poly2_common_positive_inverse"]))
                    for mi,m in enumerate(MODELS):
                        value=values[m];valid=value["inverse_valid"]
                        counts+=int(not np.array_equal(valid,p["inverse_valid"][mi]))
                        for metric,field in (("predicted_Z_mm","predicted_depth_mm"),("D_px_perstep","D_per_view")):
                            saved=p["predicted_depth_mm"][mi] if field=="predicted_depth_mm" else p["D_per_view"][mi]
                            finite=np.isfinite(saved)&np.isfinite(value[field])
                            counts+=int(not np.array_equal(np.isfinite(saved),np.isfinite(value[field])))
                            if finite.any():maxima[metric]=max(maxima[metric],float(np.max(abs(saved[finite]-value[field][finite]))))
                    for r in rr:
                        m=r["model"];mask=obs&values[m]["inverse_valid"] if r["depth_support"]=="own_positive_inverse" else allcommon if r["depth_support"]=="all3_common_positive_inverse_diagnostic" else paircommon&values[m]["inverse_valid"]
                        metrics=inherited.e40.score_geometry(values[m],record["depth_mm"],obs,mask)
                        counts+=int(int(r["n_depth_points"])!=int(mask.sum()) or int(r["inverse_failures"])!=int(np.sum(obs&~values[m]["inverse_valid"])))
                        for metric,col in (("Z_MAE_mm","mae_mm"),("bias_mm","bias_mm"),("native_forward_px","forward_component_rms_native_px")):
                            if metrics[col] is not None:maxima[metric]=max(maxima[metric],abs(float(r[col])-metrics[col]))
                            else:counts+=int(r[col]!="")
                        checked+=1
    report=dict(status="passed" if not counts and not leaks and not duplicate and max(maxima.values())==0 and not summary["fit_failures"] else "failed",
        per_frame_rows_recomputed=checked,numeric_max_abs_differences=maxima,mask_identity_or_count_errors=counts,
        training_spatial_or_source_frame_leaks=leaks,physical_test_point_repetitions_across_quadrants=duplicate,
        source_coordinates_and_strict_masks_independently_reconstructed=True,
        actual_unique_test_points=len(unique_points),expected_available_cases=summary["executable_cases"],actual_scored_cases=summary["actual_scored_cases"],
        fit_failures=summary["fit_failures"],scope="Saved fit predictions and CSV/masks/source identities reread; no refit/RAW/mainpipeline rerun; separate syntheticpoly2 forward/unit anchors")
    dump(args.root/"validation.json",report)
    if report["status"]!="passed":raise RuntimeError("E46 quadrant validation failed")


def plot(root,results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    chosen=[r for r in results if r["depth_support"]=="curve_poly2_common_positive_inverse"]
    cases=sorted({(r["dataset"],r["quadrant"]) for r in chosen})
    fig,axes=plt.subplots(1,2,figsize=(14,4.5))
    for model in ("curve","poly2"):
        lookup={(r["dataset"],r["quadrant"]):r for r in chosen if r["model"]==model}
        for ax,metric in zip(axes,("mae_mm","forward_component_rms_native_px")):
            ax.plot(range(len(cases)),[lookup[c][metric] if lookup[c][metric] is not None else np.nan for c in cases],"o-",label=model)
    for ax in axes:
        ax.set_xticks(range(len(cases)),[d[4:]+"/"+LABELS[q] for d,q in cases],rotation=60,fontsize=8);ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0].set_title("Frame-mean depth MAE (mm); curve/poly2 pair support")
    axes[1].set_title("Native forward component RMS (px); all eligible")
    fig.suptitle("Actual quadrant holdout: source frame AND every training view excluded; fixed reference")
    fig.tight_layout();fig.savefig(root/"quadrant_summary.png",dpi=145);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT);p.add_argument("--datasets",nargs="+",default=list(inherited.e40.DATASETS))
    p.add_argument("--phase",choices=("run","validate","export"),default="run")
    args=p.parse_args()
    if args.phase=="run":run(args)
    elif args.phase=="validate":validate(args)
    else:export_inventory(args.root,inherited.e40.load(args.root/"summary.json"))


if __name__=="__main__":main()
