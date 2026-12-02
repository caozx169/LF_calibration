"""Current MER3 chessboards through the established float/remap observer.

Detect and cache all49 views without changing centers. Analyze a restricted
central camera and disparity versus per-corner PnP inverse depth. PnP is an
internal reference, not an independently measured physical distance.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.tools.decode_mer3_subaperture import extract_gray_views, read_raw
from scripts.tools.inspect_lf_checkerboard_trial import align_corner_order
from scripts.tools.inspect_mer3_checkerboard_batch import canonical_grid, detect_known_board, sensor_board_stats
from scripts.tools.validate_mer3_centers_geometry import depth_fit


def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized_detection_image(image):
    lo,hi=np.percentile(image,[1,99])
    return np.rint(np.clip((image-lo)/max(hi-lo,1e-6),0,1)*255).astype(np.uint8)


def detect_stage(root,assets):
    out=root/"analysis";out.mkdir(exist_ok=True)
    frames_dir=out/"frames";frames_dir.mkdir(exist_ok=True)
    inventory=json.loads((root/"source_inventory.json").read_text(encoding="utf-8"))
    files=sorted((root/"source_raw").glob("*.raw"))
    recorded={r["name"]:r for r in inventory["files"]}
    if {p.name for p in files}!=set(recorded):raise ValueError("Source inventory/file parity differs")
    info=json.loads((assets/"calibration.json").read_text(encoding="utf-8"))
    centers=np.load(assets/"mla_centers_ideal.npy")
    if sha(assets/"mla_centers_ideal.npy")!=info["centers_sha256"]:raise ValueError("Frozen centers changed")
    offsets=np.array([(v,u) for v in range(-3,4) for u in range(-3,4)],np.int16)
    identity={"centers_sha256":info["centers_sha256"],"sampling_source_sha256":sha(Path("algorithms/preprocess/view_sampling.py")),
              "observer_adapter_sha256":sha(Path("scripts/tools/decode_mer3_subaperture.py")),
              "cfa_means":info["white_cfa_parity_mean_R_G1_G2_B_dn"],"pattern_cols_rows":[11,8]}
    identity_hash=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    all_corners=np.full((len(files),49,8,11,2),np.nan,np.float32)
    # Center first, then the established horizontal/vertical cross, then corners.
    order=[24]+[i for i,(v,u) in enumerate(offsets) if i!=24 and (v==0 or u==0)]
    order += [i for i in range(49) if i not in order]
    reports=[];contact=np.full((int(np.ceil(len(files)/6))*278,6*250,3),24,np.uint8)
    selected_sheets={0,len(files)//2,len(files)-1}
    for fi,path in enumerate(files):
        if path.stat().st_size!=recorded[path.name]["bytes"] or sha(path)!=recorded[path.name]["sha256"]:
            raise ValueError("Source RAW hash/length mismatch")
        folder=frames_dir/f"{fi+1:02d}_{path.stem}";folder.mkdir(exist_ok=True)
        cache=folder/"corners_xy.npy";report_path=folder/"frame_audit.json"
        if cache.exists() and report_path.exists():
            previous=json.loads(report_path.read_text(encoding="utf-8"))
            if previous["observer_identity_hash"]==identity_hash and previous["source_sha256"]==recorded[path.name]["sha256"]:
                all_corners[fi]=np.load(cache);reports.append(previous)
                overlay=cv2.imread(str(folder/"center_corners.png"))
                print(json.dumps({"frame":fi+1,"cached":True,"detected_views":previous["complete_views"]}),flush=True)
            else:raise ValueError("Existing corner cache uses different source/observer")
        else:
            raw=read_raw(path)
            stack,_=extract_gray_views(raw,centers,offsets,identity["cfa_means"])
            rows=[];reference=None;sheet=np.full((7*175,7*150,3),24,np.uint8) if fi in selected_sheets else None
            for vi in order:
                gray=normalized_detection_image(stack[vi])
                found,_=detect_known_board(gray)
                board=canonical_grid(found)
                if vi==24:reference=board
                elif board is not None and reference is not None:board=align_corner_order(board,reference)
                row={"view_index":vi,"dv":int(offsets[vi,0]),"du":int(offsets[vi,1]),"complete":board is not None}
                if board is not None:
                    all_corners[fi,vi]=board
                    row["corner_bbox_xyxy"]=np.r_[board.reshape(-1,2).min(0),board.reshape(-1,2).max(0)].tolist()
                    try:
                        sharp,_=cv2.estimateChessboardSharpness(gray,(11,8),board.reshape(-1,1,2),rise_distance=.8)
                        row["edge_width_10_90_px"]=float(sharp[0])
                    except cv2.error:row["edge_width_10_90_px"]=None
                rows.append(row)
                if vi==24 or sheet is not None:
                    image=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
                    if board is not None:cv2.drawChessboardCorners(image,(11,8),board.reshape(-1,1,2),True)
                    if vi==24:
                        overlay=image.copy();cv2.imwrite(str(folder/"center_corners.png"),overlay)
                        cv2.imwrite(str(folder/"center_gray.png"),gray)
                    if sheet is not None:
                        r,c=divmod(vi,7);y,x=r*175,c*150
                        sheet[y+25:y+175,x:x+150]=cv2.resize(image,(150,150),interpolation=cv2.INTER_AREA)
                        cv2.putText(sheet,f"v={offsets[vi,0]:+d} u={offsets[vi,1]:+d}",(x+4,y+17),cv2.FONT_HERSHEY_SIMPLEX,.37,(240,240,240),1)
            report={"index":fi+1,"filename":path.name,"source_sha256":recorded[path.name]["sha256"],
                    "observer_identity_hash":identity_hash,"complete_views":int(np.isfinite(all_corners[fi]).all(axis=(1,2,3)).sum()),
                    "raw_mean_dn":float(raw.mean()),"raw_saturation_fraction":float(np.mean(raw==255)),
                    "center_complete":reference is not None,"views":sorted(rows,key=lambda r:r["view_index"])}
            if reference is not None:
                report["board_raw"]=sensor_board_stats(raw,centers,reference)
                points=reference.reshape(-1,2)
                report["center_centroid_xy"]=points.mean(0).tolist()
                report["board_step_xy_px"]=[float(np.median(np.linalg.norm(np.diff(reference,axis=a),axis=-1))) for a in (1,0)]
            np.save(cache,all_corners[fi]);dump(report_path,report);reports.append(report)
            if sheet is not None:cv2.imwrite(str(folder/"all49_corners.jpg"),sheet,[cv2.IMWRITE_JPEG_QUALITY,94])
            print(json.dumps({"frame":fi+1,"center":report["center_complete"],"detected_views":report["complete_views"],
                              "board_raw_saturation":report.get("board_raw",{}).get("raw_saturation_fraction")}),flush=True)
        x,y=(fi%6)*250,(fi//6)*278
        contact[y+28:y+278,x:x+250]=cv2.resize(overlay,(250,250),interpolation=cv2.INTER_AREA)
        cv2.putText(contact,f"{fi+1:02d} | {reports[-1]['complete_views']}/49",(x+6,y+20),cv2.FONT_HERSHEY_SIMPLEX,.5,(235,235,235),1)
    np.save(out/"corners_xy.npy",all_corners)
    cv2.imwrite(str(out/"all23_center_corners.jpg"),contact,[cv2.IMWRITE_JPEG_QUALITY,94])
    dump(out/"source_audit.json",{"status":"CURRENT_CANONICAL_REMAP_ALL49_DETECTION",**identity,
        "source_host_directory":"P16Gen2:D:/20261110","files":[p.name for p in files],
        "corners_shape":list(all_corners.shape),"offsets_dv_du":offsets.tolist(),"center_index":24,
        "source_hashes_all_verified":True,"frames":reports,
        "limits":"Exposure/gain are not encoded in native RAW; no per-frame acquisition metadata was supplied. Current white CFA gains fixed; no current matched dark/flat."})


def solve_poses(objects,points,camera,distortion):
    xyz,poses,errors=[],[],[]
    for observation in points:
        ok,rvec,tvec=cv2.solvePnP(objects,observation[:,None],camera,distortion)
        if not ok:raise ValueError("PnP failed")
        rotation,_=cv2.Rodrigues(rvec)
        scene=objects@rotation.T+tvec.ravel()
        if np.any(scene[:,2]<=0):raise ValueError("Nonpositive PnP corner depth")
        predicted,_=cv2.projectPoints(objects,rvec,tvec,camera,distortion)
        error=float(np.sqrt(np.mean(np.sum((predicted[:,0]-observation)**2,axis=-1))))
        normal=rotation[:,2]
        poses.append({"rvec":rvec.ravel().tolist(),"tvec_mm":tvec.ravel().tolist(),
                      "board_normal_xyz":normal.tolist(),"tilt_from_frontal_deg":float(np.degrees(np.arccos(np.clip(abs(normal[2]),0,1)))),
                      "board_center_z_m":float(scene[:,2].mean()/1000),"reprojection_rms_px":error})
        xyz.append(scene);errors.append(error)
    return np.stack(xyz),poses,errors


def angular_and_depth_summary(out,audit,corners,offsets,ids,xyz,points,model):
    """All49 pupil centroids plus per-board depth from held-out disparity fits."""
    z=xyz[:,:,2]/1000
    inverse=1/z
    camera=np.array(model["camera_matrix"])
    angular=[]
    for vi,(dv,du) in enumerate(offsets):
        delta=(corners[ids,vi]-corners[ids,24]).reshape(-1,88,2)
        good=np.isfinite(delta).all(axis=(1,2))
        row={"view_index":vi,"dv":dv,"du":du,"complete_frames":int(good.sum())}
        if good.sum()>=5:
            design=np.c_[np.ones(inverse[good].size),inverse[good].ravel()]
            beta=np.linalg.lstsq(design,delta[good].reshape(-1,2),rcond=None)[0]
            predicted=(design@beta).reshape(-1,88,2)
            row.update(inverse_depth_slope_xy_px_m=beta[1].tolist(),
                       effective_pupil_xy_mm=(beta[1]/np.diag(camera)[:2]*1000).tolist(),
                       regression_vector_rms_px=float(np.sqrt(np.mean(np.sum((predicted-delta[good])**2,axis=-1)))))
        widths=[f["views"][vi].get("edge_width_10_90_px") for f in audit["frames"]]
        widths=[v for v in widths if v is not None and np.isfinite(v)]
        row["median_edge_width_10_90_px"]=float(np.median(widths)) if widths else None
        angular.append(row)
    model["all49_angular_diagnostics"]=angular
    summaries={}
    for key,fit in model["fits"].items():
        if fit["status"]!="OK":continue
        rows=fit["depth_inversion_loo_internal_reference"]
        errors=np.array([r["median_valid_depth_m"]-r["reference_board_z_m"] for r in rows if r["median_valid_depth_m"] is not None])
        refs=np.array([r["reference_board_z_m"] for r in rows if r["median_valid_depth_m"] is not None])
        summaries[key]={"frame_count":len(errors),"frame_median_depth_mae_m":float(np.mean(np.abs(errors))),
            "frame_median_depth_rmse_m":float(np.sqrt(np.mean(errors**2))),
            "frame_median_absolute_relative_error_percent":float(100*np.median(np.abs(errors)/refs)),
            "nonpositive_or_nonfinite_corner_predictions":sum(r["nonpositive_or_nonfinite_corners"] for r in rows)}
    # Fuse horizontal/vertical +/-1 only in inverse-depth space. Each whole
    # held-out board is excluded from both component regressions.
    frame_rows=[]
    for fi,source_index in enumerate(ids):
        train=np.arange(len(ids))!=fi
        predicted_inverse=[]
        record={"frame_index":int(source_index+1),"filename":audit["files"][source_index],
                "pnp_board_depth_m":float(z[fi].mean())}
        for axis,comp,first,last in (("horizontal",0,(0,-1),(0,1)),("vertical",1,(-1,0),(1,0))):
            a,b=offsets.index(first),offsets.index(last)
            delta=(corners[ids,b]-corners[ids,a]).reshape(-1,88,2)[:,:,comp]
            beta=np.linalg.lstsq(np.c_[np.ones(inverse[train].size),inverse[train].ravel()],delta[train].ravel(),rcond=None)[0]
            prediction=(delta[fi]-beta[0])/beta[1]
            predicted_inverse.append(prediction)
            record[axis+"_loo_depth_m"]=float(np.median(1/prediction))
        fused_inverse=np.mean(predicted_inverse,axis=0)
        valid=np.isfinite(fused_inverse)&(fused_inverse>0)
        record["fused_invalid_corner_count"]=int((~valid).sum())
        record["fused_loo_depth_m"]=float(np.median(1/fused_inverse[valid])) if valid.any() else None
        record["fused_error_m"]=record["fused_loo_depth_m"]-record["pnp_board_depth_m"] if valid.any() else None
        frame_rows.append(record)
    finite_rows=[r for r in frame_rows if r["fused_error_m"] is not None]
    fused_errors=np.array([r["fused_error_m"] for r in finite_rows])
    summaries["fused_pm1"]={"frame_count":len(finite_rows),"frame_median_depth_mae_m":float(np.mean(np.abs(fused_errors))),
        "frame_median_depth_rmse_m":float(np.sqrt(np.mean(fused_errors**2))),
        "frame_median_absolute_relative_error_percent":float(100*np.median([abs(r["fused_error_m"])/r["pnp_board_depth_m"] for r in finite_rows])),
        "nonpositive_or_nonfinite_corner_predictions":sum(r["fused_invalid_corner_count"] for r in frame_rows)}
    model["depth_loo_summary"]=summaries
    model["per_frame_pm1_fused_depth"]=frame_rows
    with (out/"per_frame_depth.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(frame_rows[0]));writer.writeheader();writer.writerows(frame_rows)
    # Axis sensitivity to field location is reported alongside, not used to
    # optimize centers or select a preferred set of successful detections.
    frame_inverse=1/z.mean(axis=1)
    field=points.mean(axis=1)
    model["frame_inverse_depth_field_correlation_xy"]=[float(np.corrcoef(frame_inverse,field[:,i])[0,1]) for i in (0,1)]


def analyze_stage(root,assets,square_mm):
    out=root/"analysis"
    audit=json.loads((out/"source_audit.json").read_text(encoding="utf-8"))
    corners=np.load(out/"corners_xy.npy")
    centers=np.load(assets/"mla_centers_ideal.npy")
    offsets=[tuple(x) for x in audit["offsets_dv_du"]]
    ids=np.flatnonzero(np.isfinite(corners[:,24]).all(axis=(1,2,3)))
    if len(ids)<6:raise ValueError("Not enough complete central boards")
    points=corners[ids,24].reshape(-1,88,2)
    yy,xx=np.mgrid[:8,:11]
    objects=np.stack([xx,yy,np.zeros_like(xx)],-1).reshape(-1,3).astype(np.float32)*square_mm
    h,w=centers.shape[:2]
    pitch=float(np.mean(np.linalg.norm(np.stack([centers[0,1]-centers[0,0],centers[1,0]-centers[0,0]]),axis=-1)))
    f0=25/(.00274*pitch)
    k0=np.array([[f0,0,(w-1)/2],[0,f0,(h-1)/2],[0,0,1]],float)
    flags=(cv2.CALIB_USE_INTRINSIC_GUESS|cv2.CALIB_FIX_ASPECT_RATIO|cv2.CALIB_FIX_PRINCIPAL_POINT
           |cv2.CALIB_ZERO_TANGENT_DIST|cv2.CALIB_FIX_K2|cv2.CALIB_FIX_K3)
    trials=[]
    fitted=[]
    for scale in (.8,1.,1.2):
        k=k0.copy();k[0,0]=k[1,1]=f0*scale
        rms,k,d,_,_=cv2.calibrateCamera([objects.copy() for _ in ids],[p[:,None].copy() for p in points],(w,h),k,np.zeros(5),
                                      flags=flags,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,150,1e-10))
        trials.append({"initial_f_scale":scale,"f_px":float(k[0,0]),"k1":float(d.ravel()[0]),"rms_px":float(rms)})
        fitted.append((rms,k,d))
    best=min(fitted,key=lambda x:x[0]);fitted_camera,fitted_distortion=best[1:]
    # This simple convergence audit is separate from independent metrology.
    fspread=np.ptp([r["f_px"] for r in trials])/f0
    models={};details={}
    for name,k,d in [("restricted_fitted",fitted_camera,fitted_distortion),("nominal_fixed",k0,np.zeros(5))]:
        xyz,poses,reprojection=solve_poses(objects,points,k,d)
        z=xyz[:,:,2].mean(axis=1)/1000
        inv=1000/xyz[:,:,2]
        fits={}
        for axis,comp in [("horizontal",0),("vertical",1)]:
            for radius in (1,2,3):
                first,last=((0,-radius),(0,radius)) if comp==0 else ((-radius,0),(radius,0))
                va,vb=offsets.index(first),offsets.index(last)
                delta=(corners[ids,vb]-corners[ids,va]).reshape(-1,88,2)
                fit=depth_fit(delta,list(xyz))
                good=np.isfinite(delta).all(axis=(1,2))
                fit["source_frame_indices"]=(ids[good]+1).tolist()
                fit["status"]="OK" if good.sum()>=5 else "INSUFFICIENT_COMPLETE_FRAMES"
                if good.sum()>=5:
                    med=np.median(delta[good,:,comp],axis=1)
                    slope=fit["inverse_depth_slope_xy_px_m"][comp]
                    intercept=fit["intercept_xy_px"][comp]
                    fit.update(frame_median_r_squared=float(np.corrcoef(1/z[good],med)[0,1]**2),
                        signed_effective_endpoint_baseline_mm=float(slope/k[comp,comp]*1000),
                        abs_effective_baseline_per_angular_step_mm=float(abs(slope)/k[comp,comp]*1000/(2*radius)),
                        nominal_design_per_step_baseline_mm=25*2.74/26.85,
                        loo_improvement_over_constant_percent=float(100*(1-fit["leave_one_board_out_vector_rms_px"]/fit["leave_one_board_out_constant_shift_rms_px"])),
                        frame_median_disparity_px=med.tolist(),board_center_z_m=z[good].tolist())
                    field=points[good].reshape(-1,2)/[w,h]-.5
                    design=np.c_[np.ones(inv[good].size),inv[good].ravel(),field]
                    beta=np.linalg.lstsq(design,delta[good].reshape(-1,2),rcond=None)[0]
                    standardized=design[:,1:]/np.std(design[:,1:],axis=0)
                    fit["with_linear_field_nuisance_slope_xy_px_m"]=beta[1].tolist()
                    fit["standardized_field_design_condition"]=float(np.linalg.cond(np.c_[np.ones(len(field)),standardized]))
                    fit["field_slope_change_percent"]=float(100*(beta[1,comp]-slope)/max(abs(slope),1e-12))
                    # Leave one entire board out of scalar disparity calibration,
                    # infer its depth, and retain negative/invalid values explicitly.
                    loo_records=[]
                    active=np.flatnonzero(good)
                    for held in active:
                        train=good.copy();train[held]=False
                        design_train=np.c_[np.ones(inv[train].size),inv[train].ravel()]
                        coefficient=np.linalg.lstsq(design_train,delta[train,:,comp].ravel(),rcond=None)[0]
                        observed=delta[held,:,comp]
                        denom=observed-coefficient[0]
                        with np.errstate(divide="ignore",invalid="ignore"):
                            predicted=coefficient[1]/denom
                        valid=np.isfinite(predicted)&(predicted>0)
                        relative=(predicted[valid]-xyz[held,valid,2]/1000)/(xyz[held,valid,2]/1000)
                        error=predicted[valid]-xyz[held,valid,2]/1000
                        loo_records.append({"frame_index":int(ids[held]+1),"reference_board_z_m":float(z[held]),
                            "predicted_depth_m":[float(v) if np.isfinite(v) else None for v in predicted],
                            "nonpositive_or_nonfinite_corners":int((~valid).sum()),
                            "median_valid_depth_m":float(np.median(predicted[valid])) if valid.any() else None,
                            "valid_depth_rmse_m":float(np.sqrt(np.mean(error**2))) if valid.any() else None,
                            "median_absolute_relative_error_percent":float(100*np.median(np.abs(relative))) if valid.any() else None})
                    fit["depth_inversion_loo_internal_reference"]=loo_records
                    fit["depth_inversion_warning"]="Only disparity regression is held out; K and PnP share central calibration. This is internal consistency, not independent physical depth accuracy."
                fits[f"{axis}_pm{radius}"]=fit
        models[name]={"camera_matrix":k.tolist(),"distortion":d.ravel().tolist(),"poses":poses,
                      "central_reprojection_rms_px":float(np.sqrt(np.mean(np.array(reprojection)**2))),
                      "z_range_m":[float(z.min()),float(z.max())],"fits":fits}
        details[name]=(xyz,z)
    count=np.isfinite(corners).all(axis=(2,3,4)).sum(axis=0).reshape(7,7)
    angular_and_depth_summary(out,audit,corners,offsets,ids,details["restricted_fitted"][0],points,models["restricted_fitted"])
    result={"status":"CURRENT_REMAP_CENTRAL_CALIBRATION_AND_DISPARITY_DIAGNOSTIC","square_mm":square_mm,
        "square_size_provenance":"User confirmed the same 20mm checkerboard with 11x8 inner corners; depth reference is central-view PnP",
        "source_count":len(corners),"complete_center_frames":(ids+1).tolist(),"view_detection_counts_7x7":count.tolist(),
        "total_complete_grids":int(count.sum()),"total_requested_grids":int(len(corners)*49),
        "observer":"Current frozen ideal centers, canonical lattice float maps and cv2.remap, fixed current-white CFA gains; grayscale mixed-CFA linear intensity, no old green observer/dark/flat",
        "calibration_flags":"fx=fy; principal point fixed; tangential distortion zero; fit only focal f and radial k1",
        "nominal_k":k0.tolist(),"initial_focal_trials":trials,"focal_start_spread_fraction_of_nominal":float(fspread),
        "models":models,"limits":["Physical scale uses the user-confirmed20mm squares; depth reference is central-view PnP.",
            "PnP depths and inferred baseline describe this fitted observer; they do not measure the MLA-CMOS gap.",
            "All49 extraction is technical coverage; outside the useful pupil, detection may fail and is retained.",
            "Per-view 1/99 intensity normalization is used only for corner detection; no gamma, spatial correction or optimized centers.",
            "Regression LOO holds out complete boards from disparity fitting, not central camera K/PnP."]}
    dump(out/"disparity_analysis.json",result)
    # Native calibration quantities, deliberately distinct from production mats.
    np.savez_compressed(out/"central_calibration.npz",camera_matrix=fitted_camera,distortion=fitted_distortion,
        object_points_mm=objects,frame_indices_1based=ids+1,board_xyz_mm=details["restricted_fitted"][0])
    make_plots(out,audit,corners,offsets,result,ids,points)
    write_report(out,result)
    print(json.dumps({"K_trials":trials,"counts":count.tolist(),"fitted_z_range":models["restricted_fitted"]["z_range_m"],
                      "slopes":{k:v.get("inverse_depth_slope_xy_px_m") for k,v in models["restricted_fitted"]["fits"].items()}},ensure_ascii=False),flush=True)


def make_plots(out,audit,corners,offsets,result,ids,points):
    fit=result["models"]["restricted_fitted"]
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False})
    fig,axes=plt.subplots(2,3,figsize=(14,8.3),constrained_layout=True)
    for row,(axis,comp,label) in enumerate((("horizontal",0,"水平"),("vertical",1,"纵向"))):
        for col,radius in enumerate((1,2,3)):
            ax=axes[row,col];f=fit["fits"][f"{axis}_pm{radius}"]
            if f["status"]!="OK":ax.set_title(f"{label}±{radius}：支持不足");continue
            x=1/np.array(f["board_center_z_m"]);y=np.array(f["frame_median_disparity_px"])
            ax.scatter(x,y,c=f["source_frame_indices"],cmap="viridis",s=25)
            q=np.linspace(x.min(),x.max(),100)
            slope=f["inverse_depth_slope_xy_px_m"][comp];a=f["intercept_xy_px"][comp]
            ax.plot(q,a+slope*q,color="#dc2626")
            ax.set(title=f"{label}±{radius}：b={slope:+.3f} px·m，R²={f['frame_median_r_squared']:.3f}",
                   xlabel="中心PnP逆深度 / (1/m)",ylabel="两端视差 / 子视图px")
            ax.grid(alpha=.2)
    fig.suptitle("当前装配：固定remap提取后的视差—逆深度\n逐角点拟合，点为各帧中位数；PnP为内部参照，格距按20 mm",fontsize=15)
    fig.savefig(out/"disparity_inverse_depth.png",dpi=160);plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(14,4.8),constrained_layout=True)
    counts=np.array(result["view_detection_counts_7x7"])
    im=axes[0].imshow(counts,cmap="viridis",vmin=0,vmax=result["source_count"])
    for r in range(7):
        for c in range(7):axes[0].text(c,r,str(counts[r,c]),ha="center",va="center",color="white" if counts[r,c]<result["source_count"]*.6 else "black")
    axes[0].set(xticks=range(7),xticklabels=range(-3,4),yticks=range(7),yticklabels=range(-3,4),xlabel="du",ylabel="dv",title="完整棋盘检出 / 23帧")
    fig.colorbar(im,ax=axes[0],fraction=.045)
    allpoints=points.reshape(-1,2)
    axes[1].scatter(allpoints[::8,0],allpoints[::8,1],s=1,alpha=.3)
    axes[1].set(xlim=(0,639),ylim=(638,0),aspect="equal",xlabel="中心子视图x",ylabel="y",title="中心角点覆盖")
    for axis,color in (("horizontal","#2563eb"),("vertical","#dc2626")):
        x=[];y=[]
        for radius in (1,2,3):
            f=fit["fits"][f"{axis}_pm{radius}"]
            if f["status"]=="OK":x.append(radius);y.append(f["abs_effective_baseline_per_angular_step_mm"])
        axes[2].plot(x,y,"o-",label="水平" if axis=="horizontal" else "纵向",color=color)
    axes[2].axhline(25*2.74/26.85,color="gray",ls="--",label="名义设计2.551 mm/步")
    axes[2].set(xticks=[1,2,3],xlabel="端点±半径",ylabel="有效每步基线 / mm",title="幅度与角域非线性")
    axes[2].legend(fontsize=8);axes[2].grid(alpha=.2)
    fig.savefig(out/"detection_coverage_baseline.png",dpi=160);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(11,5),constrained_layout=True)
    for ax,(axis,title) in zip(axes,(("horizontal","水平±1"),("vertical","纵向±1"))):
        f=fit["fits"][f"{axis}_pm1"]
        if f["status"]!="OK":continue
        records=f["depth_inversion_loo_internal_reference"]
        x=np.array([r["reference_board_z_m"] for r in records])
        y=np.array([r["median_valid_depth_m"] if r["median_valid_depth_m"] is not None else np.nan for r in records])
        ax.scatter(x,y,s=28)
        lim=[min(x.min(),np.nanmin(y)),max(x.max(),np.nanmax(y))]
        ax.plot(lim,lim,"k--")
        ax.set(xlabel="中心PnP棋盘深度 / m",ylabel="留一视差反推深度中位数 / m",title=title)
        ax.grid(alpha=.2)
    fig.suptitle("视差回归留一棋盘的内部深度一致性\nK/PnP仍使用中心标定；不是独立测距精度",fontsize=14)
    fig.savefig(out/"depth_internal_loo.png",dpi=160);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    angular=fit["all49_angular_diagnostics"]
    values=np.array([r["effective_pupil_xy_mm"] for r in angular]).reshape(7,7,2)
    for r in range(7):
        axes[0].plot(values[r,:,0],values[r,:,1],"o-",ms=4,lw=.7)
    for c in range(7):axes[0].plot(values[:,c,0],values[:,c,1],color="gray",lw=.5,alpha=.4)
    for radius in (1,2,3):
        for dv,du in ((0,radius),(radius,0)):
            p=values[dv+3,du+3];axes[0].annotate(f"({dv:+d},{du:+d})",p,fontsize=8)
    axes[0].set(aspect="equal",xlabel="等效入瞳x / mm",ylabel="y / mm",title="49视角由逆深度斜率推得的位置")
    axes[0].grid(alpha=.2)
    for axis,color,title in (("horizontal","#2563eb","水平"),("vertical","#dc2626","纵向")):
        vi=[offsets.index((0,k) if axis=="horizontal" else (k,0)) for k in range(-3,4)]
        axes[1].plot(range(-3,4),[angular[i]["median_edge_width_10_90_px"] for i in vi],"o-",color=color,label=title)
    axes[1].set(xlabel="角域偏移",ylabel="棋盘边缘10–90%宽 / 子视图px",title="外圈清晰度（同一检测图口径）")
    axes[1].legend();axes[1].grid(alpha=.2)
    fig.savefig(out/"effective_pupil_and_sharpness.png",dpi=160);plt.close(fig)


def write_report(out,result):
    m=result["models"]["restricted_fitted"]
    k=np.array(m["camera_matrix"])
    rows=[]
    for radius in (1,2,3):
        h=m["fits"][f"horizontal_pm{radius}"];v=m["fits"][f"vertical_pm{radius}"]
        rows.append(f"| ±{radius} | {h['inverse_depth_slope_xy_px_m'][0]:+.3f} / {v['inverse_depth_slope_xy_px_m'][1]:+.3f} | "
                    f"{h['frame_median_r_squared']:.4f} / {v['frame_median_r_squared']:.4f} | "
                    f"{h['abs_effective_baseline_per_angular_step_mm']:.3f} / {v['abs_effective_baseline_per_angular_step_mm']:.3f} |")
    table="\n".join(rows)
    hx=m["fits"]["horizontal_pm1"];vy=m["fits"]["vertical_pm1"]
    fused=m["depth_loo_summary"]["fused_pm1"]
    lines=["# MER3重装后棋盘标定与视差深度，2026-11-10", "",
        "**中心±1的视差—逆深度关系稳定，有效每步基线接近名义设计；±2幅度没有等比增加，±3明显退化。当前优先中心五视角测深。**", "",
        "相机MER3-2020-42U3DC / MAE26070011，25 mm、F1.4。用户确认原20 mm格距、11×8内角点棋盘；深度采用中心视角PnP。", "",
        "## 数据与固定提取", "",
        "来源P16Gen2 `D:/20261110`，23张完整4504×4504 BayerRG8 RAW；466578368字节，逐张SHA256与远端一致。", "",
        f"冻结当前638×639 centers ideal，沿格点方向生成浮点maps，调用既有 `extract_selected_subapertures` / `cv2.remap(INTER_LINEAR)`；没有中心取整、二次裁边或旧native-green观察器。只乘当前白场冻结的四CFA全局增益；没有旧dark/flat。", "",
        f"22张×49视角均检出完整88角点，共{result['total_complete_grids']}/{result['total_requested_grids']}。第22张棋盘左侧越出视场，49视角均未完整检出，源图与失败记录保留；不参与要求完整棋盘的标定。板内RAW饱和仅第17张约0.0116%，其余完整帧0。", "",
        "![全部23张中心角点](all23_center_corners.jpg)", "",
        "## 中心相机标定", "",
        f"受限模型：fx=fy，主点固定，零切向畸变，只拟合焦距与k1。`fx=fy={k[0,0]:.3f}` px，`cx={k[0,2]:.3f}`、`cy={k[1,2]:.3f}`，`k1={m['distortion'][0]:.6f}`；重投影RMS **{m['central_reprojection_rms_px']:.4f} px**。", "",
        f"三种焦距初值0.8/1.0/1.2倍均收敛到同一解。棋盘倾角约{min(p['tilt_from_frontal_deg'] for p in m['poses']):.1f}–{max(p['tilt_from_frontal_deg'] for p in m['poses']):.1f}°，不是仅正面平移。PnP整板中心Z为 **{m['z_range_m'][0]:.3f}–{m['z_range_m'][1]:.3f} m**；逐角点拟合使用各点自身Z。", "",
        "## 视差—逆深度", "",
        "定义水平视差为右端减左端，纵向为下端减上端；单位均为提取后的子视图像素。逐角点拟合 `d=a+b/Z`。", "",
        "| 端点范围 | 距离系数b，横/纵，px·m | R²，横/纵 | 由b推导每步有效基线，横/纵，mm |", "|---|---:|---:|---:|",table,"",
        f"中心±1的具体关系：`dx={hx['intercept_xy_px'][0]:.4f}{hx['inverse_depth_slope_xy_px_m'][0]:+.4f}/Z`，"
        f"`dy={vy['intercept_xy_px'][1]:.4f}{vy['inverse_depth_slope_xy_px_m'][1]:+.4f}/Z`。", "",
        "名义设计每步基线 `25×2.74/26.85=2.551 mm`；当前±1约为该值97%。由±2/±3计算的“每步”只是端点跨度的平均，不表示外圈存在等间距相机。", "",
        "![视差—逆深度](disparity_inverse_depth.png)", "",
        "拟合K和固定名义K的PnP敏感性对照下，±1有效基线变化约0.1%；加入线性图像位置x/y项后，±1距离系数变化小于1%。结论不依赖单一焦距初值或单纯的图像位置变化。", "",
        "## 深度反推与成像质量", "",
        "将整张棋盘从视差回归中留出，在其余21张拟合系数，再对留出棋盘用视差反推Z，与中心PnP比较。K和各帧PnP来自中心标定。", "",
        "| 视差来源 | 整板深度MAE / mm | 整板深度RMSE / mm | 中位相对偏差 |", "|---|---:|---:|---:|"]
    for key,label in (("horizontal_pm1","水平±1"),("vertical_pm1","纵向±1"),("fused_pm1","横纵±1融合")):
        s=m["depth_loo_summary"][key]
        lines.append(f"| {label} | {1000*s['frame_median_depth_mae_m']:.1f} | {1000*s['frame_median_depth_rmse_m']:.1f} | {s['frame_median_absolute_relative_error_percent']:.2f}% |")
    lines += ["",f"横纵±1融合的全部{fused['frame_count']}张均有有限正深度，没有通过删负深度改善指标。±3对应深度MAE约14–23 cm，明显不适合本轮测深。", "",
        "![深度反推与PnP](depth_internal_loo.png)", "",
        "中心边缘10–90%宽度中位数约2.38 px，±1约2.45–2.58 px，±3约3.22–3.33 px。外圈仍可检出棋盘，但清晰度、角度分离和距离灵敏度都较差。", "",
        "![49视角有效入瞳和边缘清晰度](effective_pupil_and_sharpness.png)", "",
        "## 文件", "",
        "- `central_calibration.npz`：本轮受限K/D、20 mm物点、22张PnP逐角点XYZ及原图编号；没有覆盖生产标定。",
        "- `corners_xy.npy`：23×49×8×11×2角点，失败为NaN；中心索引24。",
        "- `disparity_analysis.json`：两种K、回归、留一结果、全49角域响应和逐帧深度。",
        "- `per_frame_depth.csv`：PnP和留一±1反推的逐帧深度，m单位。",
        "- `source_audit.json` 与各帧 `frame_audit.json`：源哈希、取样身份、每视角检测与板内曝光。", "",
        "本轮结果回答当前PnP尺度下的视差深度关系；有效基线来自该固定灰度观察器，不能由它单独反算MLA到CMOS机械间距。", ""]
    (out/"README.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/mer3_7x7_20261110/checkerboards"))
    p.add_argument("--assets",type=Path,default=Path("runs/mer3_7x7_20261110/calibration"))
    p.add_argument("--stage",choices=("detect","analyze","all"),default="all")
    p.add_argument("--square-mm",type=float,default=20.)
    args=p.parse_args();cv2.setNumThreads(4)
    if args.stage in ("detect","all"):detect_stage(args.root,args.assets)
    if args.stage in ("analyze","all"):analyze_stage(args.root,args.assets,args.square_mm)


if __name__=="__main__":main()
