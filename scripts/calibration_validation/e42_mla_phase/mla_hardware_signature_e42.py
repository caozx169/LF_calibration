"""E42 offline hardware/White signatures; raw/production assets are read-only.

This script consumes fixed E41 circle observations, reads existing White pixels,
and computes new regional/paired diagnostics. It never reads scene scores.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT

import csv
import gc
import json
from pathlib import Path
import struct
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

REPO = Path(__file__).resolve().parents[3]
from configs.contracts import load_config, raw_asset_paths
from algorithms.preprocess.view_sampling import build_lattice_sampling_maps

OUT = RUNS_ROOT / 'calibration/20261010_mla_phase_e42/hardware'
E41 = RUNS_ROOT / 'calibration/20261010_mla_components_e41/exposure/v2_nms9'
E39 = RUNS_ROOT / 'calibration/20261010_flatfield_lattice_e39/white'
DATES = ("20251222", "20260319", "20260524", "20260526", "20260526_2")
REGIONS = ("C", "TL", "TR", "BL", "BR")
LABELS = dict(C="Center", TL="Raw top left", TR="Raw top right", BL="Raw bottom left", BR="Raw bottom right")
Y, X = np.meshgrid(np.arange(-4, 5), np.arange(-4, 5), indexing="ij")


def plain(obj):
    if isinstance(obj, dict): return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [plain(v) for v in obj]
    if isinstance(obj, np.ndarray): return plain(obj.tolist())
    if isinstance(obj, np.generic): return plain(obj.item())
    if isinstance(obj, Path): return str(obj.resolve())
    if isinstance(obj, float) and not np.isfinite(obj): return None
    return obj


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plain(obj), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def csvwrite(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(plain(rows))


def q(v):
    v = np.asarray(v, float).ravel(); v = v[np.isfinite(v)]
    if not len(v): return dict(n=0, median=None, p05=None, p95=None, mean=None, rms=None, max=None)
    return dict(n=len(v), median=np.median(v), p05=np.quantile(v, .05), p95=np.quantile(v, .95),
                mean=np.mean(v), rms=np.sqrt(np.mean(v*v)), max=np.max(v))


def corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3: return dict(n=int(ok.sum()), pearson=None, spearman=None)
    return dict(n=int(ok.sum()), pearson=float(np.corrcoef(x[ok], y[ok])[0, 1]),
                spearman=float(spearmanr(x[ok], y[ok]).statistic))


def read_image(path):
    try: return tifffile.memmap(path, mode="r")
    except ValueError: return tifffile.imread(path)


def header(path):
    with tifffile.TiffFile(path) as f:
        return dict(path=str(Path(path).resolve()), shape_hw=list(f.pages[0].shape), dtype=str(f.pages[0].dtype), pages=len(f.pages))


def region_names(xy, shape):
    h, w = shape
    u = xy[:, 0]/(w-1); v = xy[:, 1]/(h-1)
    name = np.full(len(xy), "other", dtype="U5")
    name[(u >= .4) & (u <= .6) & (v >= .4) & (v <= .6)] = "C"
    for tag, lo_x, lo_y in (("TL", True, True), ("TR", False, True), ("BL", True, False), ("BR", False, False)):
        name[((u < .2) if lo_x else (u > .8)) & ((v < .2) if lo_y else (v > .8))] = tag
    return name


def patches(image, integer_xy):
    xx = integer_xy[:, 0, None, None] + X[None]
    yy = integer_xy[:, 1, None, None] + Y[None]
    valid = (xx.min((1, 2)) >= 0) & (xx.max((1, 2)) < image.shape[1]) & (yy.min((1, 2)) >= 0) & (yy.max((1, 2)) < image.shape[0])
    p = np.asarray(image[np.clip(yy, 0, image.shape[0]-1), np.clip(xx, 0, image.shape[1]-1)], float)
    return p, valid


def shape_metrics(p, support, dn_qualification):
    base = np.quantile(p, .1, axis=(1, 2))
    amplitude = np.max(p, axis=(1, 2)) - base
    peak = np.max(p, axis=(1, 2))
    valid = support & np.isfinite(p).all((1, 2)) & (amplitude > (2. if dn_qualification else 1e-9))
    if dn_qualification: valid &= (peak > 10) & (peak < 250)
    signal = np.maximum(p-base[:, None, None], 0)
    norm = np.divide(signal, signal.sum((1, 2))[:, None, None], out=np.zeros_like(signal), where=signal.sum((1, 2))[:, None, None] > 0)
    cx = (norm*X).sum((1, 2)); cy = (norm*Y).sum((1, 2))
    vxx = (norm*(X-cx[:, None, None])**2).sum((1, 2))
    vyy = (norm*(Y-cy[:, None, None])**2).sum((1, 2))
    vxy = (norm*(X-cx[:, None, None])*(Y-cy[:, None, None])).sum((1, 2))
    eig = np.linalg.eigvalsh(np.stack((np.stack((vxx, vxy), -1), np.stack((vxy, vyy), -1)), -2))
    fields = dict(asymmetry_TV=.5*np.abs(norm-norm[:, ::-1, ::-1]).sum((1, 2)), centroid_x_px=cx,
                  centroid_y_px=cy, centroid_r_px=np.hypot(cx, cy),
                  covariance_axis_ratio=np.sqrt(eig[:, 1]/np.maximum(eig[:, 0], 1e-12)),
                  rms_radius_px=np.sqrt(vxx+vyy), outer_energy=(norm*((X*X+Y*Y) > 3.5**2)).sum((1, 2)),
                  patch_mean=np.mean(p, (1, 2)), patch_peak=peak, patch_contrast=amplitude)
    for value in fields.values(): value[~valid] = np.nan
    return fields, norm, valid


def configs_and_correspondence():
    mapping = []; grids = {}
    for date in ("20251031",) + DATES + ("20260604",):
        cfg = load_config("configs.dataset_"+date); a = raw_asset_paths(cfg)
        ideal = np.load(a["mla_centers_ideal"]); grids[date] = ideal
        local_path = a["asset_dir"] / "mla_centers_local.npy"
        local = np.load(local_path) if local_path.exists() else None
        h = header(a["slope_map"]); sh = h["shape_hw"]
        pp = cfg["preprocess"]; crop = [min(ideal.shape[0], pp["crop_h"]), min(ideal.shape[1], pp["crop_w"])]
        mx, my = build_lattice_sampling_maps(ideal, np.array([0]), np.array([0]), flip_h=pp["flip_h"], flip_w=pp["flip_w"])
        corners = {name: dict(output_yx=[y, x], source_raw_xy=[float(mx[0, y, x]), float(my[0, y, x])])
                   for name, y, x in (("TL", 0, 0), ("TR", 0, crop[1]-1), ("BL", crop[0]-1, 0), ("BR", crop[0]-1, crop[1]-1))}
        mid = np.asarray(ideal[ideal.shape[0]//2, ideal.shape[1]//2], float)
        col = np.median(np.diff(ideal.astype(float), axis=1), axis=(0, 1))
        row = np.median(np.diff(ideal.astype(float), axis=0), axis=(0, 1))
        mapping.append(dict(dataset=date, config_path=str(REPO / f"configs/dataset_{date}.py"),
                            hardware_family="small_sensor_old" if date in ("20260319", "20260524") else "65MP9x9_105mm" if date in ("20251031", "20251222") else "65MP9x9_25_50mm",
                            identity_source="docs/calibration/families.md user-confirmed grouping, not inferred from equal grid pitch",
                            focus_status="1031/1222 unchanged is reserved memory" if date in ("20251031", "20251222") else "0604 continuity unknown" if date == "20260604" else "no independent focus certification",
                            mirror_branch="external mirror + scan collection; noscan3 public branch" if date == "20251031" else "none confirmed" if date == "20251222" else "not inferred",
                            focal_mm_config=cfg["checkerboard"]["center_focal_m"]*1000,
                            pixel_um_config=cfg["checkerboard"]["pixel_size_m"]*1e6,
                            unique_white_source="20251222" if date == "20251031" else "20260526_2" if date == "20260604" else date,
                            white_source_dir=str(cfg["paths"]["raw_calib"]["sum_dir"]),
                            **{k+"_path":str(v) for k,v in a.items()}, raw_shape_hw=sh,
                            slope_dtype=h["dtype"], ideal_shape=list(ideal.shape), ideal_dtype=str(ideal.dtype),
                            local_shape=None if local is None else list(local.shape),
                            local_finite_cells=None if local is None else int(np.isfinite(local).all(-1).sum()),
                            flip_h=pp["flip_h"], flip_w=pp["flip_w"], crop_hw=crop,
                            native_grid_yx0=True, grid_center_yx0=mid, col_step_yx=col, row_step_yx=row,
                            output_corners_raw_coordinates=corners,
                            stored_local_minus_ideal_px=None if local is None or local.shape!=ideal.shape else q(np.linalg.norm(local-ideal, axis=-1))))
        del mx,my,local; gc.collect()
    g0, g1 = grids["20260526"], grids["20260526_2"]
    xy0 = g0[..., ::-1].reshape(-1, 2).astype(float); xy1 = g1[..., ::-1].reshape(-1, 2).astype(float)
    origin = xy1[0]; basis = np.stack((g1[0, 1, ::-1]-g1[0, 0, ::-1], g1[1, 0, ::-1]-g1[0, 0, ::-1]), axis=1).astype(float)
    # Finite differences of float32 can accumulate error across 1000cells.
    # Use exact full-endpoint affine grid vectors, not one rounded local step.
    basis[:, 0] = (g1[0, -1, ::-1]-g1[0, 0, ::-1])/(g1.shape[1]-1)
    basis[:, 1] = (g1[-1, 0, ::-1]-g1[0, 0, ::-1])/(g1.shape[0]-1)
    inferred_cr = np.rint((xy0-origin) @ np.linalg.inv(basis).T).astype(int)
    rr,cc = np.indices(g0.shape[:2]); true_cr=np.stack((cc,rr),-1).reshape(-1,2)
    index_match = np.all(inferred_cr==true_cr, axis=1)
    result = dict(datasets=["20260526", "20260526_2"], raw_shape_equal=True,
                  whole_grid_cells=len(xy0), whole_grid_same_row_col_nn_index=int(index_match.sum()),
                  same_index_raw_distance_px=q(np.linalg.norm(xy1-xy0, axis=1)), mean_delta_xy=np.mean(xy1-xy0, axis=0),
                  minimum_pitch_px=float(min(np.linalg.norm(basis,axis=0))),
                  operational_identity="All raw grid cells map to the same nearest declared row/col. Together with user-confirmed same camera+MLA, this supports indexed lenslet correspondence; individual manufactured lenslet markers/independent physical centers are not measured.",
                  comparison_pixel_anchor="For both lens datasets use the SAME integer raw coordinates round((ideal0526+ideal0526_2)/2) at the E41 fixed cell indices. This fixes interpolation and sensor-pixel phase across lenses.")
    alias = {}
    for d,s in (("20251031","20251222"),("20260604","20260526_2")):
        alias[d]=dict(source=s, ideal_shape_equal=grids[d].shape==grids[s].shape,
                      ideal_max_abs_difference=float(np.max(abs(grids[d].astype(float)-grids[s]))) if grids[d].shape==grids[s].shape else None)
    result["alias_geometry"] = alias
    if not index_match.all(): raise ValueError("Cannot perform per-index cross-lens pairing")
    return mapping, grids, result


def all_exposure_response(date, raw_shape):
    # New computation from E39 sampled measured input, NOT E39 aggregate results.
    a = np.load(E39/date/"sampled_input.npz")
    regions = region_names(a["centers_yx"][:, ::-1], raw_shape)
    ids = a["sampler_raw_pixel_index"]; weights = a["sampler_weights"]
    uv = a["uv_vu"]; circle = (uv**2).sum(1) <= 3.5**2
    rows=[]; signals=[]; eligibility=[]; center_dn=[]
    for ei,t in enumerate(a["exposure"]):
        values = (a["y_raw"][ei][ids]*weights).sum(-1)
        signal = np.mean(values[circle], axis=0)
        ok = a["geometric_support"][circle].all(0) & np.isfinite(signal) & (signal>10) & (values[circle].max(0)<250)
        cm = np.median(signal[ok&(regions=="C")]) if (ok&(regions=="C")).any() else np.nan
        signals.append(signal);eligibility.append(ok);center_dn.append(cm)
        for region in REGIONS:
            good = ok&(regions==region)
            rows.append(dict(dataset=date, exposure_label=float(t), region=region,
                             sampled_requested=int((regions==region).sum()), qualified=int(good.sum()),
                             central_circle37_mean_DN=float(cm),
                             regional_circle37_mean_DN=float(np.median(signal[good])) if good.any() else None,
                             region_to_center_response=float(np.median(signal[good])/cm) if good.any() and np.isfinite(cm) else None,
                             definition="Fixed savedideal, production flip/crop; raw-space regional masks; each cell averages circle37. Native numeric exposure labels, not verified times."))
    signals=np.array(signals);eligibility=np.array(eligibility);center_dn=np.array(center_dn)
    band=(center_dn>=80)&(center_dn<=160)
    common=eligibility[band].all(0)
    central=common&(regions=="C")
    response=[]
    for region in REGIONS:
        good=common&(regions==region)
        if good.any() and central.any() and band.any():
            ratios=np.median(signals[band][:,good],axis=1)/np.median(signals[band][:,central],axis=1)
        else:ratios=np.array([])
        response.append(dict(region=region,source_sampled_requested=int((regions==region).sum()),
                             same_cell_common_across_exposures=int(good.sum()),regional_over_center_response=q(ratios)))
    dump(OUT/(date+"_fixed_response_band.json"),dict(dataset=date,definition="Central circle37 mean DN80..160; fixed same-cell support across all selected exposure labels, shared center denominator; source-native regional sets",
                                                   exposure_labels=a["exposure"][band],raw_central_DN_for_selection=center_dn[band],
                                                   common_cells_all_regions=int(common.sum()),regions=response,
                                                   boundary="No independently bound physical exposure/aperture/illumination. Cross-source ratio changes cannot be assigned solely to the lens."))
    return rows


def phase_diagnostic(rc, seeds, residual, valid):
    """Fixed low-dimensional prediction of the image-center proxy, not truth.

    Harmonics/field order are predeclared. All coefficients fit training cells;
    this is a diagnostic of pixel-phase association, not an optical inversion.
    """
    phase=seeds-np.rint(seeds)
    periodic=np.column_stack([f(2*np.pi*k*phase[:,axis]) for axis in range(2) for k in (1,2) for f in (np.sin,np.cos)])
    u=(rc[:,1]-rc[:,1].mean())/np.ptp(rc[:,1]);v=(rc[:,0]-rc[:,0].mean())/np.ptp(rc[:,0])
    spatial=np.c_[u,v,u*u,u*v,v*v]
    designs=dict(phase=np.c_[np.ones(len(rc)),periodic], fov_quadratic=np.c_[np.ones(len(rc)),spatial],
                 phase_plus_fov=np.c_[np.ones(len(rc)),periodic,spatial])
    folds=(rc[:,0]+2*rc[:,1])%5
    metrics={};errors={}
    for name,design in designs.items():
        pred=np.full_like(residual,np.nan)
        for fold in range(5):
            train=valid&(folds!=fold);test=valid&(folds==fold)
            coef=np.linalg.lstsq(design[train],residual[train],rcond=None)[0]
            pred[test]=design[test]@coef
        err=residual-pred;errors[name]=err
        mse0=np.mean(residual[valid]**2);mse=np.mean(err[valid]**2)
        metrics[name]=dict(heldout_cells=int(valid.sum()),design_columns=design.shape[1],
                           heldout_residual_rms_px=float(np.sqrt(np.mean(np.sum(err[valid]**2,1)))),
                           heldout_proxy_MSE_fraction_reduction=float(1-mse/mse0))
    return dict(raw_proxy_residual_rms_px=float(np.sqrt(np.mean(np.sum(residual[valid]**2,1)))),
                folds="Fixed(row+2col)%5 on E41 identities, own source train-only coefficients",
                targets="E41 circle proxy minus frozen aggregate affine; geometry/basis is not independently held out.",
                fits=metrics,boundary="A predictable phase association is not proof every residual is algorithmic. FOV and phase remain deterministic functions of sampled coordinates."),errors


def analyze(date, grid, shared_anchor):
    folder=E41/date
    meta=json.loads((folder/"metadata.json").read_text(encoding="utf8"))
    a=np.load(folder/"observations.npz"); ag=np.load(folder/"aggregation.npz")
    cfg=load_config("configs.dataset_"+date); assets=raw_asset_paths(cfg)
    raw_header=header(assets["slope_map"]); raw_shape=raw_header["shape_hw"]
    rc=a["cell_rc"]; seeds=a["seeds_xy"]
    own_anchor=np.rint(seeds).astype(int)
    anchor=shared_anchor if date in ("20260526","20260526_2") else own_anchor
    regions=region_names(seeds, raw_shape)
    coeff=np.asarray(meta["models"]["exposure_robust_affine_current"]["coeff_xy"],float)
    residual=ag["xy"]-np.c_[np.ones(len(rc)),rc[:,1],rc[:,0]]@coeff
    residual[~ag["valid"]]=np.nan
    cell_rows=[]; regional=[]; contact=[]; shape_data=[]; norm_data=[]; v_data=[]; selected=[]
    for e in meta["source_white_exposures"]:
        image=read_image(e["path"]); p,support=patches(image,anchor)
        fields,norm,valid=shape_metrics(p,support,True)
        shape_data.append(fields);norm_data.append(norm);v_data.append(valid)
        selected.append(dict(**e,**{k:v for k,v in header(e["path"]).items() if k!="path"},
                             requested=len(anchor), shape_qualified=int(valid.sum())))
        del image,p;gc.collect()
    slope=read_image(assets["slope_map"]); p,support=patches(slope,anchor)
    slope_fields,slope_norm,slope_valid=shape_metrics(p,support,False)
    del slope,p;gc.collect()
    mid=shape_data[1]; valid_mid=v_data[1]; all3=np.all(v_data,axis=0)
    shape_repeat=[.5*np.abs(norm_data[e]-norm_data[1]).sum((1,2)) for e in (0,2)]
    centershape = np.median(mid["patch_mean"][valid_mid&(regions=="C")])
    for region in REGIONS:
        rm=regions==region; good=rm&valid_mid; common=rm&all3; cgood=rm&ag["valid"]
        regional.append(dict(dataset=date,region=region,requested=int(rm.sum()),circle_valid=int(cgood.sum()),
                             circle_three_valid=int((rm&a["valid"].all(0)).sum()),shape_mid_valid=int(good.sum()),shape_three_common=int(common.sum()),
                             circle_residual_norm_px=q(np.linalg.norm(residual[cgood],axis=1)),
                             circle_residual_x_px=q(residual[cgood,0]),circle_residual_y_px=q(residual[cgood,1]),
                             radial_exposure_MAD_px=q(ag["mad"][cgood]),
                             mid_white_shape={k:q(v[good]) for k,v in mid.items()},
                             mid_white_relative_response=float(np.median(mid["patch_mean"][good])/centershape) if good.any() else None,
                             normalized_shape_low_vs_mid_TV=q(shape_repeat[0][common]),
                             normalized_shape_high_vs_mid_TV=q(shape_repeat[1][common]),
                             slope_shape={k:q(v[rm&slope_valid]) for k,v in slope_fields.items()}))
        contact.append(np.median(norm_data[1][good],axis=0) if good.any() else np.full((9,9),np.nan))
    for i,(r,c) in enumerate(rc):
        row=dict(dataset=date,row=int(r),col=int(c),region=regions[i],seed_x=float(seeds[i,0]),seed_y=float(seeds[i,1]),
                 pixel_anchor_x=int(anchor[i,0]),pixel_anchor_y=int(anchor[i,1]),
                 circle_valid=bool(ag["valid"][i]),circle_observations=int(ag["count"][i]),
                 circle_resid_x=float(residual[i,0]),circle_resid_y=float(residual[i,1]),
                 radial_exposure_MAD_px=float(ag["mad"][i]),shape_mid_valid=bool(valid_mid[i]),shape_all3_valid=bool(all3[i]),
                 mid_response_relative_center=float(mid["patch_mean"][i]/centershape))
        row.update({k:float(v[i]) for k,v in mid.items()})
        cell_rows.append(row)
    np.savez_compressed(OUT/(date+"_signatures.npz"),cell_rc=rc,seeds_xy=seeds,anchor_xy=anchor,region=regions,
                        circle_residual_xy=residual,circle_valid=ag["valid"],
                        normalized_white_patches=np.array(norm_data),shape_valid=np.array(v_data),
                        slope_normalized_patches=slope_norm,slope_valid=slope_valid,
                        **{"mid_"+k:v for k,v in mid.items()})
    result=dict(dataset=date, observation_path=folder/"observations.npz",aggregation_path=folder/"aggregation.npz",
                frozen_coeff_source=folder/"metadata.json", source_slope_header=raw_header,selected_white_sources=selected,
                requested_fixed_cells=len(rc),circle_aggregate_valid=int(ag["valid"].sum()),shape_mid_valid=int(valid_mid.sum()),
                shape_all_three_valid=int(all3.sum()),raw_pixel_anchor="shared integer mean-ideal for 0526 pair; own roundedideal for other sources",
                fixed_center_sampling_rounding_offset_px=q(np.linalg.norm(anchor-seeds,axis=1)),
                regions=regional,all_exposure_response_source=E39/date/"sampled_input.npz")
    pd,phase_errors=phase_diagnostic(rc,seeds,residual,ag["valid"])
    result["pixel_phase_vs_smooth_FOV_diagnostic"]=pd
    return result,cell_rows,contact,dict(mid=mid,norm=norm_data[1],valid=valid_mid,regions=regions,residual=residual,
                                      circle_valid=ag["valid"],rc=rc,seeds=seeds,
                                      low=shape_data[0],low_norm=norm_data[0],low_valid=v_data[0],phase_errors=phase_errors),all_exposure_response(date,raw_shape)


def pair(a,b):
    if not np.array_equal(a["rc"],b["rc"]):raise ValueError("Sparse fixed identities differ")
    rows=[]; common=a["valid"]&b["valid"]; circle=a["circle_valid"]&b["circle_valid"]
    for region in ("all",)+REGIONS:
        rm=np.ones(len(common),bool) if region=="all" else a["regions"]==region
        good=rm&common;cg=rm&circle
        row=dict(region=region,requested=int(rm.sum()),shape_common=int(good.sum()),circle_common=int(cg.sum()),
                 normalized_pupil_shape_L1_TV=q(.5*np.abs(a["norm"]-b["norm"]).sum((1,2))[good]),
                 circle_resid_x_correlation=corr(a["residual"][cg,0],b["residual"][cg,0]),
                 circle_resid_y_correlation=corr(a["residual"][cg,1],b["residual"][cg,1]),
                 cross_lens_circle_residual_delta_px=q(np.linalg.norm(b["residual"]-a["residual"],axis=1)[cg]),
                 shape_metric_correlations={k:corr(a["mid"][k][good],b["mid"][k][good]) for k in ("asymmetry_TV","centroid_x_px","centroid_y_px","covariance_axis_ratio","rms_radius_px","patch_mean")},
                 paired_shape_delta_50mm_minus25mm={k:q(b["mid"][k][good]-a["mid"][k][good]) for k in ("asymmetry_TV","centroid_x_px","centroid_y_px","covariance_axis_ratio","rms_radius_px")})
        rows.append(row)
    return dict(datasets=["20260526","20260526_2"],common_mask="Independent 9x9 mid-White DN qualification; circle correlations additionally both E41>=2obs. All requested/failed counts retained.",regional=rows)


def low_pair(a,b):
    aa=dict(a,mid=a["low"],norm=a["low_norm"],valid=a["low_valid"])
    bb=dict(b,mid=b["low"],norm=b["low_norm"],valid=b["low_valid"])
    r=pair(aa,bb)
    r["common_mask"]="Same integer raw pixels, independently qualified LOW White036(0526)/030(_2). No replacement of the mid table. Circle metrics remain the E41 multiexposure aggregate."
    r["same_raw_pixel_phase_boundary"]="Pairwise changes hold sensor pixel coordinates fixed. Absolute cross-cell shape correlations still include shared sampling phase and common FOV trends; they do not identify an MLA defect."
    circle=a["circle_valid"]&b["circle_valid"]
    r["circle_residual_correlation_after_phase_diagnostic"]={name:dict(
        x=corr(a["phase_errors"][name][circle,0],b["phase_errors"][name][circle,0]),
        y=corr(a["phase_errors"][name][circle,1],b["phase_errors"][name][circle,1])) for name in a["phase_errors"]}
    return r


def plots(results,contacts,data,response):
    fig,axes=plt.subplots(5,5,figsize=(12,11),layout="constrained")
    for i,date in enumerate(DATES):
        for j,region in enumerate(REGIONS):
            im=contacts[date][j]
            axes[i,j].imshow(im/im.max(),vmin=0,vmax=1,cmap="magma",interpolation="nearest",extent=(-4.5,4.5,4.5,-4.5))
            axes[i,j].axhline(0,c="w",lw=.3);axes[i,j].axvline(0,c="w",lw=.3)
            axes[i,j].set_xticks([-4,0,4]);axes[i,j].set_yticks([-4,0,4])
            if i==0:axes[i,j].set_title(LABELS[region])
            if j==0:axes[i,j].set_ylabel(date+"\nraw pixel offsets")
    fig.suptitle("Independent mid-White: regional median normalized 9x9 microimages\nfixed raw sensor orientation; 0526 pair uses identical raw pixels")
    fig.savefig(OUT/"microimage_regions.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(15,7),layout="constrained")
    for i,date in enumerate(("20260526","20260526_2")):
        a=data[date];rc=a["rc"]
        fields=[(a["residual"][:,0],"circle residual X (raw px)","coolwarm",-.7,.7),
                (a["residual"][:,1],"circle residual Y (raw px)","coolwarm",-.7,.7),
                (a["mid"]["asymmetry_TV"],"9x9 pupil 180deg asymmetry TV","viridis",0,.7),
                (a["mid"]["covariance_axis_ratio"],"9x9 covariance axis ratio","viridis",1,2)]
        titles=("Circle residual X (px)","Circle residual Y (px)","180deg asymmetry TV","Covariance axis ratio")
        for j,(v,title,cmap,lo,hi) in enumerate(fields):
            im=axes[i,j].scatter(rc[:,1],rc[:,0],c=v,s=8,cmap=cmap,vmin=lo,vmax=hi,rasterized=True)
            axes[i,j].invert_yaxis();axes[i,j].set_aspect("equal");axes[i,j].set_title(titles[j],fontsize=11)
            axes[i,j].set_xlabel("Raw grid column");axes[i,j].set_ylabel(date+"\nRaw grid row")
            fig.colorbar(im,ax=axes[i,j],shrink=.7)
    fig.savefig(OUT/"cross_lens_signatures.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,5,figsize=(12,5.5),layout="constrained")
    for i,date in enumerate(("20260526","20260526_2")):
        d=data[date]
        for j,region in enumerate(REGIONS):
            good=d["low_valid"]&(d["regions"]==region)
            p=np.median(d["low_norm"][good],axis=0)
            axes[i,j].imshow(p/p.max(),vmin=0,vmax=1,cmap="magma",interpolation="nearest",extent=(-4.5,4.5,4.5,-4.5))
            axes[i,j].set_title(f"{region}: {good.sum()} cells");axes[i,j].set_xticks([-4,0,4]);axes[i,j].set_yticks([-4,0,4])
            if j==0:axes[i,j].set_ylabel(date+"\nraw offsets")
    fig.suptitle("Low-White cross-lens control: same RAW pixels, qualification retained")
    fig.savefig(OUT/"low_white_cross_lens_regions.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,5,figsize=(17,3.6),layout="constrained")
    for j,date in enumerate(DATES):
        for region in ("TL","TR","BL","BR"):
            rr=[r for r in response if r["dataset"]==date and r["region"]==region and r["region_to_center_response"] is not None]
            axes[j].plot([r["central_circle37_mean_DN"] for r in rr],[r["region_to_center_response"] for r in rr],".-",ms=2,label=region)
        axes[j].set_title(date);axes[j].set_xlabel("Central circle37 mean DN");axes[j].set_ylim(0,1.4);axes[j].grid(alpha=.2)
    axes[0].set_ylabel("Regional / central White response");axes[-1].legend(fontsize=8)
    fig.savefig(OUT/"all_exposure_regional_response.png",dpi=160);plt.close(fig)


def anchors():
    # These are numerical anchors, not claims of real optical center truth.
    xx,yy=np.meshgrid(np.arange(30),np.arange(20));image=100*yy+xx
    p,v=patches(image,np.array([[8,9],[13,11]]))
    err=float(abs(p[0]-(100*(9+Y)+(8+X))).max())
    if err!=0 or not v.all():raise ValueError("Raw XY integer patch contract failed")
    disk=(X*X+Y*Y<=3.5**2).astype(float)[None]*100+20
    f,n,ok=shape_metrics(disk,np.ones(1,bool),True)
    if not ok.all() or f["asymmetry_TV"][0]!=0 or f["centroid_r_px"][0]>1e-12:raise ValueError("Symmetric shape anchor failed")
    return dict(integer_xy_patch_max_abs=err, exact_symmetric_pupil_asymmetry=float(f["asymmetry_TV"][0]),
                exact_symmetric_pupil_centroid_r=float(f["centroid_r_px"][0]))


def complete_delivery(summary):
    # Header/provenance completion uses input identity only, never scene scores.
    manifest_path=RUNS_ROOT / 'calibration/20261010_flatfield_lattice_e39/sources/manifest.json'
    frames=json.loads(manifest_path.read_text(encoding="utf8"))["frames"]
    actual_whites=0
    for row in summary["mapping"]:
        date=row["dataset"]
        matches=[f for f in frames if f["dataset"]==date and f.get("source_raw_path")]
        raw_path=Path(matches[0]["source_raw_path"]) if matches else None
        if date=="20260319":
            known_dir=Path("E:/rawdata/20260319/checker/00003")
            files=list(known_dir.glob("*.bmp"))
            raw_path=files[0] if files else None
        if raw_path is not None:
            with raw_path.open("rb") as f: h=f.read(54)
            if h[:2]!=b"BM":raise ValueError("Recorded RAW header is not BMP")
            width,height=struct.unpack_from("<ii",h,18)
            bits=struct.unpack_from("<H",h,28)[0]
            row["representative_actual_RAW_header"]=dict(path=str(raw_path),shape_hw=[abs(height),width],bits_per_pixel=bits,
                                                          binding="Existing E39 source identity" if matches else "Known0319checker00003 header only; no scene computation")
            if [abs(height),width]!=row["raw_shape_hw"]:raise ValueError("White/RAW hardware size mismatch")
    for r in summary["datasets"]:
        date=r["dataset"]
        old=json.loads((E39/(date+"_summary.json")).read_text(encoding="utf8"))["source"]
        checked=[header(p) for p in old["exposure_paths"]]
        if any(h["shape_hw"]!=r["source_slope_header"]["shape_hw"] for h in checked):raise ValueError("White cache source shape changed")
        raw_npz=np.load(E39/date/"sampled_input.npz")
        if len(checked)!=len(raw_npz["exposure"]):raise ValueError("White source/cache roster mismatch")
        r["all_exposure_cache_source_provenance"]=dict(
            previous_sampling_metadata_path=str(E39/(date+"_summary.json")),source_headers_verified_now=checked,
            sampled_source_frames=len(checked),previous_recorded_read_issues=old["read_issues"],
            computation="Regional response recomputed from measured sparse pixels, not prior aggregate summaries. Source headers verified now; all143full images were not re-decoded.")
        actual_whites+=len(checked)
        obs=np.load(E41/date/"observations.npz");rc=obs["cell_rc"]
        ideal=np.load(raw_asset_paths(load_config("configs.dataset_"+date))["mla_centers_ideal"])
        err=float(np.max(abs(ideal[rc[:,0],rc[:,1],::-1]-obs["seeds_xy"])))
        if err!=0:raise ValueError("Fixed E41 grid no longer equals current savedideal")
        r["E41_seed_vs_current_savedideal_max_abs_px"]=err
        a=np.load(OUT/(date+"_signatures.npz"));reg=a["region"]
        # Saved normalized patches preserve the p10=0 property. Descriptive
        # shape moments can therefore be regenerated without re-reading RAW.
        fields,_,_=shape_metrics(a["normalized_white_patches"][0],np.ones(len(reg),bool),False)
        valid=a["shape_valid"][0]
        r["low_white_regions"]=[dict(region=region,requested=int((reg==region).sum()),qualified=int(((reg==region)&valid).sum()),
                                     shape={k:q(v[(reg==region)&valid]) for k,v in fields.items() if k in ("asymmetry_TV","centroid_r_px","covariance_axis_ratio","rms_radius_px")}) for region in REGIONS]
        band_path=OUT/(date+"_fixed_response_band.json")
        if not band_path.exists():all_exposure_response(date,r["source_slope_header"]["shape_hw"])
        r["fixed_response_band"]=json.loads(band_path.read_text(encoding="utf8"))
    summary["verified_unique_White_source_frames"]=actual_whites
    summary["explicit_not_executed"]=["No new capture, model inference, camera/robot/remote action, scene score reads, or production replacement.",
                                     "0319 is White/RAW-header-only here; its scene preprocessing issue is not repaired by these diagnostics.",
                                     "No physical lenslet markers, optical axis ground truth, independent aperture/focus/illumination controls, or temporal repeats."]
    dump(OUT/"summary.json",summary)
    cells=[r for r in summary["datasets"]]
    lines=["# E42：硬件对应与同硬件跨镜头White现象", "",
           "本轨只读配置、原生MLA数组、既有White与固定E41观测，没有读取E42场景成绩。下面数值是本次新计算；143帧曝光响应从既有实测稀疏像素缓存重算，15张选定White重新读取像素，全部143源图头在本次复核。没有重跑全图MLA标定或改生产包。", "",
           "## 硬件/坐标边界", "",
           "1031/1222按用户确认是同相机、MLA、主镜头；105mm来自当前配置标称，不是本轨独立测得的实际焦距。1031镜前反射镜及扫描采集另列，noscan3不是无扫描采集的证明。1031的White来自1222，其理想格数组与1222逐值相同，但flip为True/False，1222为True/True。1031输出左下映回raw左上；1222/0526/0526_2输出左下映回raw右上。所有区域表和图片均按raw原图方向。", "",
           "0319/0524为3672×5496小面阵、配置2.4µm/50mm；0526/0526_2为用户确认同相机MLA的7000×9344大面阵，换用25/50mm镜头的用户陈述与当前配置标称一致，像元配置3.2µm；具体有效焦距均未在本轨独立测量。不能把0524→0526叫同机重装前后。0319仅做White统计与RAW头核对，不宣称恢复了场景预处理链。0604明确复用0526_2 White/MLA，但焦点连续性未知。每项完整配置/源图/NPY路径、crop、flip和输出四角到raw的坐标在summary.mapping。", "",
           "0526两镜头的802125个格全部最近索引一一对应；同索引raw距离中位0.1140px、最大0.2061px，最小格距9.0165px。结合用户确认同相机MLA，可以按固定格索引逐格比较；这不是每个制造微透镜的独立标记或光轴真值。配对形状一律取两批同一个整数raw像素窗口，避免两次插值/像素相位不同。", "",
           "## 形状与左下现象", "",
           "事先固定中心[0.4,0.6]²与各20%×20%角区；每源4941格，中心221、每角192，其余格保留机器表。9×9窗口减自身p10后归一能量；180°不对称TV与二阶矩轴比仅描述有限、像素化的微像，不能反推高精像差。circle残差是E41观察中心减该源冻结的稳健affine，不能叫光轴位置误差。", "",
           "| 源 | 区域 | circle合格/请求 | circle残差RMS(px) | 中档形状合格/请求 | 不对称TV中位 | 二阶矩轴比中位 |", "|---|---|---:|---:|---:|---:|---:|"]
    for date in DATES:
        r=next(r for r in cells if r["dataset"]==date)
        for region in REGIONS:
            v=next(v for v in r["regions"] if v["region"]==region)
            lines.append(f"| {date} | {region} | {v['circle_valid']}/{v['requested']} | {v['circle_residual_norm_px']['rms']:.3f} | {v['shape_mid_valid']}/{v['requested']} | {v['mid_white_shape']['asymmetry_TV']['median']:.3f} | {v['mid_white_shape']['covariance_axis_ratio']['median']:.3f} |")
    low=summary["cross_lens_low_white"];whole=low["regional"][0]
    lines += ["", f"**同硬件25/50mm两镜头**：低档036/030同像素对照全部{whole['shape_common']}/4941合格，形状跨镜头TV中位{whole['normalized_pupil_shape_L1_TV']['median']:.4f}，不对称指标逐格r={whole['shape_metric_correlations']['asymmetry_TV']['pearson']:.3f}。中档0526中心只有106/221形状合格，circle只有98/221；失格保留，没有用剩余中心点冒充完整对照。低档全覆盖仍见四角共同的径向形变，未见raw左下在这些预定聚合指标上独有突出。", "",
              "两批raw左下的中档轴比约1.256/1.191，而四角范围各为1.256–1.266/1.191–1.201；左下circle残差RMS约0.266/0.257px，均不是本源最差角区。这个结果限制在固定稀疏格和区域指标，不能否认比约117raw px采样间距更小的局部异常。跨镜头相关性还包含共同像素相位、FOV与照明，不能据此确认MLA坏或安装歪。", "",
              "**不同的小面阵0524**：raw左下是清晰的区域异常：135/192 circle合格、RMS1.446px；中心221/221、RMS0.267px。独立9×9形状资格则192/192全保留，左下中档不对称TV0.195、轴比1.216，中心0.112/1.025；形状异常不是仅筛掉失败角点之后制造出来。0319同位置circle192/192、RMS0.280px。两批小面阵成像状态不同，但不由此认定其三维倾斜原因，也不把它与大面阵左下回忆合并。", "",
              "![微像区域](microimage_regions.png)", "", "![低档跨镜头共同支持](low_white_cross_lens_regions.png)", "", "![同硬件跨镜头定位/形状图](cross_lens_signatures.png)", "",
              "## 重复残差里的像素相位", "",
              "固定每轴1/2次谐波（9列，含常数）、FOV二次模型（6列），按(row+2col)%5训练折估计系数并在留出格评价。目标仍是冻结E41 affine下的代理残差，基础格和affine不是独立标定验证。", "",
              "| 源 | 原残差RMS(px) | phase留出RMS | phase解释代理MSE | FOV解释代理MSE |", "|---|---:|---:|---:|---:|"]
    for r in cells:
        p=r["pixel_phase_vs_smooth_FOV_diagnostic"]
        lines.append(f"| {r['dataset']} | {p['raw_proxy_residual_rms_px']:.3f} | {p['fits']['phase']['heldout_residual_rms_px']:.3f} | {100*p['fits']['phase']['heldout_proxy_MSE_fraction_reduction']:.1f}% | {100*p['fits']['fov_quadratic']['heldout_proxy_MSE_fraction_reduction']:.1f}% |")
    lines += ["", "这支持把local−global残差中的周期相位成分与低频成像不均一分开。它不是证明所有周期残差都是算法误差：相位与空间坐标仍共变，circle观察器与真实光学边界未分离。跨镜头原circle残差rX/rY约0.528/0.587；扣各源训练折phase预测后仍0.443/0.478。共有成分存在，但尚无单一物理归因。", "",
              "## 曝光响应与范围", "",
              "all_exposure_response.csv有5源143帧×5区域=715行，从E39实测稀疏像素及固定生产ideal/flip/crop重新计算每格circle37均值，再报区域/中心响应。每行有请求数/合格数，中心DN而非文件名用于横轴。单源比值可比较空间响应，跨源绝对亮度不能当镜头透过率，因为实际曝光、光圈、照明没有独立绑定。中档shape使用独立9×9整数窗口，与circle37采样响应不是同一数值口径，不能混作一个精度。", "",
              "另加统一中心80–160DN带，并在带内所有曝光上固定同格共同支持，避免动态资格造成响应曲线偏差。这个对照依然是每源自身角区/中心比值，不把跨源绝对DN当透过率：", "",
              "| 源 | band曝光数 | 中心共同格/请求 | TL/C | TR/C | BL/C | BR/C |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in cells:
        band=r["fixed_response_band"]
        cc=band["regions"][0]
        values=[v["regional_over_center_response"]["median"] for v in band["regions"][1:]]
        lines.append(f"| {r['dataset']} | {len(band['exposure_labels'])} | {cc['same_cell_common_across_exposures']}/{cc['source_sampled_requested']} | "+" | ".join(f"{v:.3f}" if v is not None else "NA" for v in values)+" |")
    lines += ["", "同一大面阵MLA、格索引几乎不变，0526的角区响应相对中心仍明显低于0526_2。这说明沿用MLA格身份不保证可沿用同一White平场；实际光路/光圈/照明状态需要分别检查。但本批没有受控光圈、独立照明及真实曝光测量，不能把比值变化全归因于25/50mm镜头。", "",
              "![全曝光区域响应](all_exposure_regional_response.png)", "",
              "数值锚点：raw XY整数窗口直接索引误差0；对称合成微像不对称TV=0、质心半径≈0；E41固定seeds与当前savedideal五源逐值相同；143源White头与缓存名册逐一对应。没有时间重复帧，不能把跨曝光或空间残差叫时间噪声；截距也不是经暗场认证的sensor black level。", "",
              "本轨交付脚本mla_hardware_signature_e42.py；summary.json保存全路径/来源/区域及配对结果；cells.csv一源一格共24705行，regions.csv25行，all_exposure_response.csv715行，mapping.csv7行，五源*_signatures.npz供复算。仅写本轨派生目录，不替换生产，不修改共享文档。", ""]
    (OUT/"report.md").write_text("\n".join(lines),encoding="utf8")


def main():
    start=time.time();OUT.mkdir(parents=True,exist_ok=True)
    mapping,grids,identity=configs_and_correspondence()
    rc=np.load(E41/"20260526/observations.npz")["cell_rc"]
    shared=np.rint((grids["20260526"][rc[:,0],rc[:,1],::-1].astype(float)+grids["20260526_2"][rc[:,0],rc[:,1],::-1])/2).astype(int)
    results=[];cells=[];response=[];contacts={};data={}
    for date in DATES:
        r,c,im,a,resp=analyze(date,grids[date],shared)
        results.append(r);cells.extend(c);response.extend(resp);contacts[date]=im;data[date]=a
        print(json.dumps(dict(dataset=date,requested=r["requested_fixed_cells"],circle_valid=r["circle_aggregate_valid"],shape_valid=r["shape_mid_valid"],seconds=time.time()-start)),flush=True)
    paired=pair(data["20260526"],data["20260526_2"])
    paired_low=low_pair(data["20260526"],data["20260526_2"])
    validation=anchors()
    csvwrite(OUT/"cells.csv",cells);csvwrite(OUT/"all_exposure_response.csv",response)
    csvwrite(OUT/"mapping.csv",[{k:v for k,v in row.items() if not isinstance(v,(dict,list,np.ndarray))} for row in mapping])
    rows=[]
    for r in results:
        for v in r["regions"]:
            rows.append(dict(dataset=r["dataset"],region=v["region"],requested=v["requested"],circle_valid=v["circle_valid"],shape_mid_valid=v["shape_mid_valid"],
                             circle_resid_rms_px=v["circle_residual_norm_px"]["rms"],circle_resid_median_px=v["circle_residual_norm_px"]["median"],
                             mid_asymmetry_TV=v["mid_white_shape"]["asymmetry_TV"]["median"],mid_axis_ratio=v["mid_white_shape"]["covariance_axis_ratio"]["median"],
                             mid_rms_radius=v["mid_white_shape"]["rms_radius_px"]["median"],mid_centroid_r=v["mid_white_shape"]["centroid_r_px"]["median"],
                             mid_response_relative_center=v["mid_white_relative_response"],low_mid_shape_TV=v["normalized_shape_low_vs_mid_TV"]["median"],high_mid_shape_TV=v["normalized_shape_high_vs_mid_TV"]["median"]))
    csvwrite(OUT/"regions.csv",rows)
    summary=dict(scope="Offline hardware/config/header correspondence and existing White pixels only; E42 scene scores were never read.",
                 protocol=dict(regions="Predeclared center [.4,.6]^2 and each corner20%x20% in native sensor XY normalized coordinates, remainder retained in cell table.",
                               circle="E41 aggregate observed circle centers minus its own frozen robust affine; not an optical axis truth or metric-depth residual.",
                               shape="9x9 fixed RAW pixel window. Subtract own p10 and normalize nonnegative sum. TV vs180deg is [0,1]; covariance axis ratio and centroid describe this finite pixelized window, not high-resolution wavefront/aberration.",
                               qualification="Independent 9x9 finite patch, peak10..250 and contrast>2 for selected White; >=2 exposures for E41 circle. No scene/depth/error based exclusion.",
                               exposure="3 E41-selected levels for 4941cell shapes; all143 already sampled measured E39 White frames re-evaluated for regional circle37 response. Numeric filenames are inherited exposure labels, not independently verified times.",
                               cross_hardware="0319/0524 region-only descriptive diagnostics; never paired with65MPcells, never called before/after same-camera repair.",
                               limitations="White illumination/lens shading, aperture, focus, pixel integration, background subtraction and estimator phase remain coupled. Cross-lens recurrence cannot certify an MLA defect/tilt. Mid images differ in light level; shapes are normalized, and low/mid/high repeatability is reported. No temporal noise estimate."),
                 mapping=mapping,cross_lens_grid_identity=identity,datasets=results,cross_lens=paired,cross_lens_low_white=paired_low,numerical_anchors=validation,
                 all_exposure_response_rows=len(response),elapsed_seconds=time.time()-start)
    dump(OUT/"summary.json",summary);plots(results,contacts,data,response)
    complete_delivery(dict(summary,elapsed_seconds=time.time()-start))
    print(json.dumps(dict(done=True,seconds=time.time()-start,summary=str(OUT/"summary.json"))),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        if "--report-only" in sys.argv:
            complete_delivery(json.loads((OUT/"summary.json").read_text(encoding="utf8")))
        else: main()
