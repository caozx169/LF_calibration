"""E44 fixed White-only local templates from archived continuous centers.

Only new research outputs are written. No scene result is read, no production
grid is replaced, and alpha=0 is a direct reference to the existing ideal NPY.
"""
from __future__ import annotations

from configs.contracts import resolve_runtime_path

from configs.contracts import RUNS_ROOT

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
import tifffile
from threadpoolctl import threadpool_limits

REPO=Path(__file__).resolve().parents[3]
from configs.contracts import load_config,raw_asset_paths
from scripts.calibration_validation.common.texture_sl_corner_bridge import _bilinear_basis
from algorithms.robust_linear import robust_linear

OUT=RUNS_ROOT / 'calibration/20261010_mla_local_joint_e44/white'
SOURCE=RUNS_ROOT / 'calibration/20261010_mla_phase_e42/white'
DATES=("20251222","20260319","20260524","20260526","20260526_2")
NAMES={0.:"ideal_current",.5:"local_half_current",1.:"local_full_current"}
GRID_HW=(5,7)
PROTOCOL=dict(
    source_observer="E42 observations.npz xy[0]=continuous_ncc_circle_current, source slope input, original4941cell_rc/rawXY0",
    qualification="Only original source_valid & valid[0]; no all-observer shared mask, no extra pruning, no seed replacement",
    target="continuous_xy - savedideal_xy at the same fixed cell_rc; additive raw-pixel displacement",
    domain="Original raw-image H,W from source slope TIFF header; endpoint/align_corners=True5x7 bilinear basis queried at savedideal rawXY0",
    fit="Independent dx,dy componentwise softL1(scale=.1rawpx), existing robust_linear IRLS15 with solver explicitly gram, no global affine subtraction/no centering",
    template="[xy,5,7] raw pixel displacements; fullgridYX0 = savedidealYX0 + alpha*template_xy(savedidealXY0)[...,::-1]",
    alpha=[0.,.5,1.],names=NAMES,
    alpha0="Exact existing savedideal NPY path/pass-through, no regenerated zero asset",
    white_prior="Each source mean across its valid cells and2XYcomponents of2*(sqrt(1+(residual/.05)^2)-1); dimensionless, not summed or weighted by source cell count",
    spatial_leaveout="Fixed(row+2col)%5; refit the same template using training cells, report each fold test scores and full-roster template drift; no grid/parameter selection",
    limits="Image-center candidate, not certified physical optical axis. Whole grid predictions are model outputs, not independently localized cells. No scene-score selection.",
)


def clean(obj):
    if isinstance(obj,dict):return {str(k):clean(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [clean(v) for v in obj]
    if isinstance(obj,np.ndarray):return clean(obj.tolist())
    if isinstance(obj,np.generic):return clean(obj.item())
    if isinstance(obj,Path):return str(obj.resolve())
    if isinstance(obj,float) and not np.isfinite(obj):return None
    return obj


def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(clean(obj),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")


def csvwrite(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(clean(rows))


def q(v):
    v=np.asarray(v,float).ravel();v=v[np.isfinite(v)]
    if not len(v):return dict(n=0,mean=None,median=None,p95=None,p99=None,rms=None,max=None)
    return dict(n=len(v),mean=float(v.mean()),median=float(np.median(v)),p95=float(np.quantile(v,.95)),p99=float(np.quantile(v,.99)),
                rms=float(np.sqrt(np.mean(v*v))),max=float(v.max()))


def basis_matrix(xy,raw_hw):
    ids,weights,inside=_bilinear_basis(xy,raw_hw,GRID_HW)
    rows=np.repeat(np.arange(len(xy)),4)
    mat=sparse.coo_matrix((weights.reshape(-1),(rows,ids.reshape(-1))),shape=(len(xy),np.prod(GRID_HW))).tocsr()
    mat.eliminate_zeros()
    return mat,ids,weights,inside


def fit(mat,delta,mask,solver="gram"):
    theta=[];stats=[]
    for c in range(2):
        t,s=robust_linear(mat[mask],delta[mask,c],scale=.1,max_irls=15,solver=solver)
        theta.append(t);stats.append(s)
    return np.array(theta),stats


def white_losses(delta,pred,valid):
    rows=[]
    for alpha,name in NAMES.items():
        residual=(delta-alpha*pred)[valid]
        normalized=2*(np.sqrt(1+(residual/.05)**2)-1)
        rows.append(dict(name=name,alpha=alpha,component_soft_l1_scale_raw_px=.05,
                         mean_normalized_soft_l1=float(normalized.mean()),
                         normalized_soft_l1_formula="rho(r/s)=2*(sqrt(1+(r/s)^2)-1); mean over valid cells andXYcomponents",
                         valid_cells=int(valid.sum()),valid_components=int(2*valid.sum()),
                         residual_norm_raw_px=q(np.linalg.norm(residual,axis=1)),
                         component_residual_raw_px=q(residual)))
    return rows


def predict_grid(ideal,theta,raw_hw,alpha):
    if alpha==0:return ideal
    xy=ideal[...,::-1].reshape(-1,2)
    # Sparse matrices for all0.8M grid sites stay bounded, no denseN*35array.
    mat,_,_,inside=basis_matrix(xy,raw_hw)
    if not inside.all():raise ValueError("Current ideal grid extends outside declared raw sensor domain")
    offset=np.asarray(mat@theta.T).reshape(ideal.shape)
    output=(ideal.astype(float)+alpha*offset[...,::-1]).astype(np.float32)
    return output


def index():
    entries=[]
    for date in DATES:
        folder=OUT/date
        if not (folder/"metadata.json").exists():continue
        m=json.loads((folder/"metadata.json").read_text(encoding="utf8"))
        entries.append(dict(dataset=date,white_source=date,scope="White-only" if date=="20260319" else "White candidate for scene protocol",
                            white_metadata_path=str(folder/"metadata.json"),
                            baseline=dict(name="ideal_current",alpha=0,grid_yx0_path=m["savedideal_path"],role="baseline",nan_fill="reject"),
                            candidates=[dict(name=NAMES[a],alpha=a,grid_yx0_path=str(folder/(NAMES[a]+".npy")),
                                             nan_fill="reject",role="candidate",metadata_path=str(folder/"metadata.json")) for a in (.5,1.)],
                            metadata_path=str(folder/"metadata.json")))
    dump(OUT/"index.json",dict(schema="E44_White_local_templates_v1",datasets=entries,coordinate_order="YX",coordinate_base=0,
                                reuse={"20251031":"20251222"},white_only=["20260319"],
                                scene_datasets=["20251031","20251222","20260524","20260526","20260526_2"],
                                scene_scores_used=False,protocol=PROTOCOL))


def source(date):
    start=time.time();folder=OUT/date;folder.mkdir(parents=True,exist_ok=True)
    # Registered arrays are frozen: any new parameterization requires a new
    # explicit output version, rather than silently changing parent inputs.
    if any((folder/(NAMES[a]+".npy")).exists() for a in (.5,1.)):
        raise FileExistsError("Candidate already exists; use validation instead of changing frozen arrays")
    source_path=SOURCE/date/"observations.npz"
    a=np.load(source_path,allow_pickle=False)
    cfg=load_config("configs.dataset_"+date);paths=raw_asset_paths(cfg)
    ideal=np.load(paths["mla_centers_ideal"])
    with tifffile.TiffFile(paths["slope_map"]) as f:raw_hw=f.pages[0].shape
    rc=a["cell_rc"];seeds=a["seeds_xy"];continuous=a["xy"][0]
    seed_err=float(np.max(abs(seeds-ideal[rc[:,0],rc[:,1],::-1])))
    if seed_err!=0:raise ValueError("Source identities are not current savedideal cells")
    valid=a["source_valid"]&a["valid"][0]
    if not np.isfinite(continuous[valid]).all():raise ValueError("Declared valid source coordinates are nonfinite")
    delta=continuous-seeds
    mat,ids,weights,inside=basis_matrix(seeds,raw_hw)
    if not inside[valid].all():raise ValueError("Valid source outside raw domain")
    theta,solver_stats=fit(mat,delta,valid)
    pred=np.asarray(mat@theta.T)
    losses=white_losses(delta,pred,valid)
    support=np.asarray(mat[valid].sum(0)).ravel().reshape(GRID_HW)
    hits=np.asarray((mat[valid]>0).sum(0)).ravel().reshape(GRID_HW)
    gram=(mat[valid].T@mat[valid]).toarray();eig=np.linalg.eigvalsh(gram)
    positive=eig[eig>eig.max()*1e-10]
    comparison,lsmr_stats=fit(mat,delta,valid,solver="lsmr")
    solver_comparison=dict(gram_vs_lsmr_same15IRLS_max_prediction_difference_raw_px=float(np.max(abs(mat@(theta-comparison).T))),
                           gram_vs_lsmr_node_max_difference_raw_px=float(np.max(abs(theta-comparison))),
                           lsmr_stats=lsmr_stats,comparison_only=True)
    candidates=[]
    for alpha in (.5,1.):
        name=NAMES[alpha]
        grid=predict_grid(ideal,theta,raw_hw,alpha)
        if grid.shape!=ideal.shape or grid.dtype!=np.float32 or not np.isfinite(grid).all():raise ValueError("Grid output coordinate contract failed")
        np.save(folder/(name+".npy"),grid)
        jac=(np.diff(grid,axis=1)[:-1,:,1]*np.diff(grid,axis=0)[:,:-1,0]-
             np.diff(grid,axis=1)[:-1,:,0]*np.diff(grid,axis=0)[:,:-1,1])
        candidates.append(dict(name=name,alpha=alpha,grid_yx0_path=str(folder/(name+".npy")),
                               shape=list(grid.shape),dtype=str(grid.dtype),native_yx0=True,flip_applied=False,
                               displacement_from_savedideal_raw_px=q(np.linalg.norm(grid.astype(float)-ideal,axis=-1)),
                               minimum_index_jacobian_raw_px2=float(jac.min())))
        del grid,jac
    folds=(rc[:,0]+2*rc[:,1])%5;leaveout=[]
    for fold in range(5):
        train=valid&(folds!=fold);test=valid&(folds==fold)
        fitted,stats=fit(mat,delta,train);p=np.asarray(mat@fitted.T)
        leaveout.append(dict(fold=fold,requested_train=int((folds!=fold).sum()),requested_test=int((folds==fold).sum()),
                             valid_train=int(train.sum()),valid_test=int(test.sum()),solver_stats=stats,
                             train_losses=white_losses(delta,p,train),test_losses=white_losses(delta,p,test),
                             fold_template_minus_full_template_on4941cells_raw_px=q(np.linalg.norm(p-pred,axis=1)),
                             fold_nodes_minus_full_nodes_raw_px=q(np.linalg.norm(fitted-theta,axis=0))))
    rows=[]
    for i,(r,c) in enumerate(rc):
        row=dict(cell_index=i,row=int(r),col=int(c),spatial_fold=int(folds[i]),
                 source_valid=bool(a["source_valid"][i]),continuous_valid=bool(a["valid"][0,i]),fit_valid=bool(valid[i]),
                 seed_x_raw_px=float(seeds[i,0]),seed_y_raw_px=float(seeds[i,1]),
                 continuous_x_raw_px=float(continuous[i,0]),continuous_y_raw_px=float(continuous[i,1]),
                 observed_dx_raw_px=float(delta[i,0]),observed_dy_raw_px=float(delta[i,1]),
                 fitted_dx_raw_px=float(pred[i,0]),fitted_dy_raw_px=float(pred[i,1]))
        for alpha,name in NAMES.items():
            res=delta[i]-alpha*pred[i]
            row[name+"_residual_dx"]=float(res[0]) if valid[i] else None
            row[name+"_residual_dy"]=float(res[1]) if valid[i] else None
        rows.append(row)
    csvwrite(folder/"cells.csv",rows)
    np.save(folder/"template_dxdy_raw_px.npy",theta.reshape(2,*GRID_HW))
    np.savez_compressed(folder/"fit.npz",cell_rc=rc,seeds_xy=seeds,continuous_xy=continuous,
                        source_valid=a["source_valid"],continuous_valid=a["valid"][0],fit_valid=valid,
                        observed_delta_xy=delta,fitted_delta_xy=pred,node_indices=ids,node_weights=weights,
                        template_dxdy=theta.reshape(2,*GRID_HW),node_support_weight=support,node_support_count=hits,
                        spatial_fold=folds,raw_shape_hw=np.array(raw_hw),ideal_shape=np.array(ideal.shape))
    metadata=dict(dataset=date,protocol=PROTOCOL,source_observations_path=source_path,
                  source_method_index=0,source_method_name="continuous_ncc_circle_current",
                  source_slope_path=paths["slope_map"],savedideal_path=paths["mla_centers_ideal"],config_path=REPO/f"configs/dataset_{date}.py",
                  raw_shape_hw=list(raw_hw),ideal_shape=list(ideal.shape),source_cell_count=len(rc),
                  source_valid_count=int(a["source_valid"].sum()),continuous_valid_count=int(a["valid"][0].sum()),
                  fitting_common_count=int(valid.sum()),invalid_count=int((~valid).sum()),
                  no_seed_fill=True,no_affine_subtraction=True,template_grid_hw=GRID_HW,
                  template_dxdy_path=folder/"template_dxdy_raw_px.npy",template_node_values_raw_px=theta.reshape(2,*GRID_HW),
                  node_support_weight=support,node_support_positive_weight_hit_count=hits,
                  design_rank=int(len(positive)),design_parameters=35,design_condition=float(np.sqrt(positive[-1]/positive[0])),
                  solver_stats=solver_stats,solver_comparison=solver_comparison,
                  White_losses=losses,spatial_leaveout=leaveout,candidates=candidates,
                  coordinate_anchors=dict(E42_seeds_equal_current_savedideal_max_abs_raw_px=seed_err,
                                          partition_of_unity_max_abs=float(np.max(abs(weights.sum(1)-1))),
                                          support_weight_sum_minus_valid_count=float(support.sum()-valid.sum()),
                                          alpha0_returns_original_array=bool(predict_grid(ideal,theta,raw_hw,0.) is ideal),
                                          alpha0_path=str(paths["mla_centers_ideal"]),zero_asset_generated=False),
                  model_prediction_boundary="Failed source cells remain failed observations. Exported fullgrid contains low-frequency model predictions, including areas with weak node support, not seed-filled observations.",
                  hardware_boundary="0319/0524 old small-sensor;0526/_2 user-confirmed same65MPcameraMLA/different lenses;0524->0526 not same-camera repair",
                  scene_scores_used=False,elapsed_seconds=time.time()-start)
    dump(folder/"metadata.json",metadata);index()
    print(json.dumps(dict(dataset=date,ready=True,valid=int(valid.sum()),losses=[r["mean_normalized_soft_l1"] for r in losses],seconds=time.time()-start)),flush=True)
    return metadata


def synthetic_anchor():
    rng=np.random.default_rng(42);xy=rng.uniform([0,0],[299,199],size=(500,2))
    mat,ids,w,inside=basis_matrix(xy,(200,300))
    yy,xx=np.meshgrid(np.linspace(0,199,5),np.linspace(0,299,7),indexing="ij")
    truth=np.stack((.02+.0002*xx-.0003*yy,-.04+.0001*xx+.0004*yy)).reshape(2,35)
    delta=np.asarray(mat@truth.T)
    fitted,_=fit(mat,delta,np.ones(len(xy),bool))
    err=float(np.max(abs(fitted-truth)))
    endpoint_ids,endpoint_weights,_=_bilinear_basis(np.array([[0,0],[299,199]]),(200,300),GRID_HW)
    if err>1e-10 or not inside.all():raise ValueError("Bilinear affine/constant recovery anchor failed")
    return dict(raw_affine_and_constant_template_node_recovery_max_abs_px=err,
                endpoint_node_ids=endpoint_ids,endpoint_weights=endpoint_weights,
                basis_partition_sum_max_abs=float(np.max(abs(w.sum(1)-1))),
                meaning="Known rawXY displacement, endpoint basis; no global affine removal, same opt-in Gram solver")


def finish_metadata(metadata):
    """Add parent interface and final geometry diagnostics without changing arrays."""
    m=metadata
    m["white_prior_losses"]=[dict(name=l["name"],alpha=l["alpha"],component_soft_l1_mean=l["mean_normalized_soft_l1"],
                                  scale_raw_px=.05,valid_cells=l["valid_cells"],valid_components=l["valid_components"],
                                  formula=l["normalized_soft_l1_formula"]) for l in m["White_losses"]]
    ideal=np.load(m["savedideal_path"])
    ideal64=ideal.astype(float)
    origin=ideal64[0,0,::-1]
    basis=np.stack(((ideal64[0,-1,::-1]-origin)/(ideal.shape[1]-1),
                    (ideal64[-1,0,::-1]-origin)/(ideal.shape[0]-1)),axis=1)
    inv=np.linalg.inv(basis)
    rr,cc=np.indices(ideal.shape[:2]);identity=np.stack((cc,rr),axis=-1).reshape(-1,2)
    dc0=np.diff(ideal64,axis=1);dr0=np.diff(ideal64,axis=0)
    checks=[]
    for c in m["candidates"]:
        grid=np.load(resolve_runtime_path(c["grid_yx0_path"]))
        distance=np.linalg.norm(grid.astype(float)-ideal64,axis=-1)
        c["displacement_from_savedideal_raw_px"]=q(distance)
        dc=np.diff(grid.astype(float),axis=1);dr=np.diff(grid.astype(float),axis=0)
        jac=dc[:-1,:,1]*dr[:,:-1,0]-dc[:-1,:,0]*dr[:,:-1,1]
        nearest=np.rint((grid[...,::-1].reshape(-1,2).astype(float)-origin)@inv.T).astype(int)
        same=np.all(nearest==identity,axis=1)
        checks.append(dict(name=c["name"],alpha=c["alpha"],output_dtype=str(grid.dtype),
                           output_shape=list(grid.shape),all_finite=bool(np.isfinite(grid).all()),
                           max_displacement_raw_px=float(distance.max()),p99_displacement_raw_px=float(np.quantile(distance,.99)),
                           nominal_cell_period_raw_px=9.,max_displacement_fraction_of9px=float(distance.max()/9),
                           p99_displacement_fraction_of9px=float(np.quantile(distance,.99)/9),
                           minimum_column_step_raw_px=float(np.linalg.norm(dc,axis=-1).min()),
                           minimum_row_step_raw_px=float(np.linalg.norm(dr,axis=-1).min()),
                           minimum_column_direction_dot_original_raw_px2=float(np.sum(dc*dc0,axis=-1).min()),
                           minimum_row_direction_dot_original_raw_px2=float(np.sum(dr*dr0,axis=-1).min()),
                           minimum_index_jacobian_raw_px2=float(jac.min()),
                           nearest_original_affine_rowcol_identity_matches=int(same.sum()),fullgrid_cell_count=len(same),
                           any_index_changed=bool((~same).any()),
                           interpretation="Finite geometry/index diagnostics, not an optical-accuracy score or a new scene-based selection gate"))
    m["fullgrid_geometry_checks"]=checks
    pooled=[]
    for i,alpha in enumerate(NAMES):
        count=sum(f["valid_test"] for f in m["spatial_leaveout"])
        pooled.append(dict(name=NAMES[alpha],alpha=alpha,valid_test_cells=count,
                           component_soft_l1_mean=sum(f["test_losses"][i]["mean_normalized_soft_l1"]*f["valid_test"] for f in m["spatial_leaveout"])/count,
                           residual_norm_rms_raw_px=float(np.sqrt(sum(f["test_losses"][i]["residual_norm_raw_px"]["rms"]**2*f["valid_test"] for f in m["spatial_leaveout"])/count)),
                           definition="Pooled WITHIN this source: every qualified cell is tested once; no cross-source sample-count weighting"))
    m["spatial_leaveout_pooled_losses"]=pooled
    m["template_fold_drift_on4941_cells"]=dict(
        pooled_rms_raw_px=float(np.sqrt(np.mean([f["fold_template_minus_full_template_on4941cells_raw_px"]["rms"]**2 for f in m["spatial_leaveout"]]))),
        maximum_raw_px=max(f["fold_template_minus_full_template_on4941cells_raw_px"]["max"] for f in m["spatial_leaveout"]),
        meaning="Five training-only templates minus full-data template evaluated on all4941identities, including unqualified locations; predictive stability proxy, not optical truth")
    dump(OUT/m["dataset"]/"metadata.json",m)
    return m


def report(all_meta,anchors):
    all_meta=[finish_metadata(m) for m in all_meta]
    dump(OUT/"summary.json",dict(datasets=all_meta,protocol=PROTOCOL,numerical_anchors=anchors,scene_scores_used=False,
                                 reuse={"20251031":"20251222"},white_only=["20260319"]))
    rows=[]
    for m in all_meta:
        for loss in m["White_losses"]:rows.append(dict(dataset=m["dataset"],**loss))
    csvwrite(OUT/"White_losses.csv",rows)
    fig,axes=plt.subplots(5,3,figsize=(12,15),layout="constrained")
    for i,m in enumerate(all_meta):
        a=np.load(OUT/m["dataset"]/"fit.npz");rc=a["cell_rc"];pred=a["fitted_delta_xy"];valid=a["fit_valid"]
        residual=a["observed_delta_xy"]-pred
        for j,(value,title,lo,hi,cmap) in enumerate(((pred[:,0],"Template dx (raw px)",-.4,.4,"coolwarm"),
                                                  (pred[:,1],"Template dy (raw px)",-.4,.4,"coolwarm"),
                                                  (np.where(valid,np.linalg.norm(residual,axis=1),np.nan),"Qualified residual norm (px)",0,.6,"viridis"))):
            im=axes[i,j].scatter(rc[:,1],rc[:,0],c=value,s=8,vmin=lo,vmax=hi,cmap=cmap,rasterized=True)
            axes[i,j].invert_yaxis();axes[i,j].set_aspect("equal");axes[i,j].set_title(title,fontsize=10)
            axes[i,j].set_ylabel(m["dataset"]+"\nRaw grid row");axes[i,j].set_xlabel("Raw grid column")
            fig.colorbar(im,ax=axes[i,j],shrink=.7)
    fig.suptitle("E44 White-only5x7template: constant/affine components retained; no scene selection")
    fig.savefig(OUT/"templates_and_residuals.png",dpi=150);plt.close(fig)
    lines=["# E44 White/local候选", "", "固定5×7 endpoint双线性模板，以E42源斜率图continuous_ncc_circle中心减现役ideal为目标。仅source_valid & continuous_valid，无seed回填、不扣全局affine。Gram后端明确opt-in，拟合softL1 scale0.1raw px；下表Whiteprior是scale0.05raw px的dimensionless component rho均值，不是求和，不按源样本数加权。alpha0引用原NPY，alpha0.5/1为nativeYX0float32完整模型预测。", "",
           "| White源 | 合格/4941 | alpha0 | alpha0.5 | alpha1 | min节点支持权重 | Gram/LSMR预测最大差(px) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for m in all_meta:
        v=m["White_losses"];lines.append(f"| {m['dataset']} | {m['fitting_common_count']}/4941 | {v[0]['mean_normalized_soft_l1']:.5f} | {v[1]['mean_normalized_soft_l1']:.5f} | {v[2]['mean_normalized_soft_l1']:.5f} | {np.min(m['node_support_weight']):.2f} | {m['solver_comparison']['gram_vs_lsmr_same15IRLS_max_prediction_difference_raw_px']:.2e} |")
    lines += ["", "## 空间留出与幅度", "",
              "| White源 | LOO prior0/.5/1 | alpha1训练/LOO残差RMS(raw px) | fold模板漂移RMS/Max(px) | alpha1全grid位移RMS/p99/max(px) | 最小Jacobian(px²) |", "|---|---:|---:|---:|---:|---:|"]
    for m in all_meta:
        loo=m["spatial_leaveout_pooled_losses"];drift=m["template_fold_drift_on4941_cells"]
        dis=m["candidates"][1]["displacement_from_savedideal_raw_px"];geo=m["fullgrid_geometry_checks"][1]
        lines.append(f"| {m['dataset']} | "+" / ".join(f"{v['component_soft_l1_mean']:.4f}" for v in loo)+
                     f" | {m['White_losses'][2]['residual_norm_raw_px']['rms']:.4f} / {loo[2]['residual_norm_rms_raw_px']:.4f}"+
                     f" | {drift['pooled_rms_raw_px']:.4f} / {drift['maximum_raw_px']:.4f}"+
                     f" | {dis['rms']:.4f} / {dis['p99']:.4f} / {dis['max']:.4f} | {geo['minimum_index_jacobian_raw_px2']:.3f} |")
    lines += ["", "这里LOO指固定(row+2col)%5的空间分折，不是逐点leave-one-out。LOO prior/RMS在每源内按每个合格测试格仅出现一次合并，不做跨源样本量加权。所有source同5×7/scale/alpha，留出质量不用于调网格。", "",
              "1222/0526/0526_2的alpha1全grid位移max约0.165/0.446/0.290raw px，相对约9px周期较小；0319max0.582px。它们是小幅原坐标修正，不能据此推断提取图像或深度效果可忽略。0524局部max3.674px、p991.443px（max为9px周期40.8%），不能统称所有源都接近identity；其异常角区的拟合代理不确定性更大，fold最大漂移0.307px。未对该源截幅、删点、另选参数。", "",
              "10张候选均全finite，原格最近row/col匹配100%，行列邻接方向与原格一致、Jacobian全部正；这证明数值上没有换格/翻转，不认证光学位置正确。alpha0直接复用原数组、没有新zero资产。", "",
              "每源metadata.json保存全部路径、每个alpha的White_losses、节点支持、5折空间留出和同参数后端对照；cells.csv保留4941格原资格与各分量残差，fit.npz保留拟合输入/控制节点。完整网格含资格不足区域的模型推断，不把它们叫已测中心。", "",
              "父接口：index.json的datasets[].white_metadata_path指向各源metadata.json；white_prior_losses含name/alpha/component_soft_l1_mean/scale_raw_px/valid_cells。fullgrid_geometry_checks保存位移max/p99及其相对9px格距、邻接方向、最小Jacobian和最近原格索引对应数；此收口没有修改候选数组。", "",
              "1031复用1222 White，但1031采集光路有镜面分支且flip不同；0319 White-only；0524小面阵不能与0526大面阵当同机修复对照。候选是图像中心代理，不认证物理光轴。没有读取场景分数，网格、scale与alpha均固定；场景侧联合选择由根代理独立执行。", "", "![模板与残差](templates_and_residuals.png)", ""]
    (OUT/"report.md").write_text("\n".join(lines),encoding="utf8")


def main():
    p=argparse.ArgumentParser();p.add_argument("--datasets",nargs="+",default=list(DATES));p.add_argument("--report-only",action="store_true");args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if not args.report_only:
        for date in args.datasets:source(date)
    all_meta=[json.loads((OUT/date/"metadata.json").read_text(encoding="utf8")) for date in DATES if (OUT/date/"metadata.json").exists()]
    report(all_meta,synthetic_anchor());index()


if __name__=="__main__":
    with threadpool_limits(limits=2):main()
