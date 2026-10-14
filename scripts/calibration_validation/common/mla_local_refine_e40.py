"""E40 halo edge localization with fixed legacy MLA identities, source read-only.

Two geometries at most: a robust cubic displacement field, and a constrained
9x11 bilinear field.  Scene errors never select either candidate.  Coordinates
are native zero-based raw sensor YX in the exported full grids.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT, resolve_runtime_path

import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

REPO=Path(__file__).resolve().parents[3]
from configs.contracts import load_config
from algorithms.raw_calib.mla_calibration import fit_circle_algebraic

OUT=RUNS_ROOT / 'calibration/20261010_mla_refinement_e40/local'
DATES=("20251222","20260319","20260524","20260526","20260526_2")
ANGLES=np.arange(48)*2*np.pi/48
DIRECTIONS=np.c_[np.cos(ANGLES),np.sin(ANGLES)]
TRIPLES=np.array([(i,(i+a)%48,(i+b)%48) for i in range(0,48,2) for a,b in ((15,31),(7,15))])


def dump(path,value):
    def clean(x):
        if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x,(tuple,list)):return [clean(v) for v in x]
        if isinstance(x,np.ndarray):return clean(x.tolist())
        if isinstance(x,np.generic):return clean(x.item())
        if isinstance(x,Path):return str(x)
        if isinstance(x,float) and not np.isfinite(x):return None
        return x
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")


def csvwrite(path,rows):
    if not rows:return
    with Path(path).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)


def q(v):
    a=np.asarray(v).ravel();a=a[np.isfinite(a)]
    if not len(a):return dict(n=0,mean=None,median=None,p95=None,rms=None,max=None)
    return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),p95=float(np.percentile(a,95)),
                rms=float(np.sqrt(np.mean(a*a))),max=float(a.max()))


def read_image(path):
    try:return tifffile.memmap(path,mode="r")
    except ValueError:return tifffile.imread(path)


def circle_old(image,seed,window_shift=(0,0)):
    integer=np.rint(seed).astype(int)+np.asarray(window_shift,int)
    x,y=integer;patch=np.asarray(image[y-5:y+6,x-5:x+6],np.float32)
    if patch.shape!=(11,11) or not np.isfinite(patch).all():return np.full(2,np.nan),False
    cx,cy,r,ok=fit_circle_algebraic(patch)
    xy=integer-5+[cx,cy]
    return xy,bool(ok and np.isfinite(xy).all() and np.linalg.norm(xy-seed)<2)


def circle_from_three(points):
    x,y,z=points
    design=2*np.stack((y-x,z-x))
    target=np.array([np.dot(y,y)-np.dot(x,x),np.dot(z,z)-np.dot(x,x)])
    if abs(np.linalg.det(design))<1e-6:return None
    center=np.linalg.solve(design,target)
    return np.r_[center,np.linalg.norm(center-x)]


def halo_arc_center(image,seed,radius=4.,window_shift=(0,0),radius_anchor=None):
    """Fit an aperture rim from outward edge rays, with a true filter halo.

    The circle target is an image-defined parent aperture rim, not its clipped
    area or intensity centroid.  Neighboring circles may occupy the halo.
    Partial arcs must span several quadrants; ambiguous/short arcs are failures.
    """
    integer=np.rint(seed).astype(int)+np.asarray(window_shift,int)
    x,y=integer;halo=10
    h,w=image.shape
    fail=dict(xy=np.full(2,np.nan),valid=False,reason="boundary_or_invalid",radius=np.nan,
              rim_rms=np.nan,inlier_rays=0,arc_quadrants=0,contrast=np.nan,center_shift=np.nan)
    if x-halo<0 or y-halo<0 or x+halo>=w or y+halo>=h:return fail
    patch=np.asarray(image[y-halo:y+halo+1,x-halo:x+halo+1],np.float64)
    if not np.isfinite(patch).all():return fail
    core=patch[5:16,5:16]
    contrast=float(np.percentile(core,95)-np.percentile(core,5))
    fail["contrast"]=contrast
    if contrast<1e-6:fail["reason"]="flat";return fail
    patch=(patch-np.percentile(core,5))/contrast
    # Differentiate after including10px halo, never reflect at an11px pupil crop.
    gx=gaussian_filter(patch,.65,order=(0,1),mode="nearest",truncate=3.)
    gy=gaussian_filter(patch,.65,order=(1,0),mode="nearest",truncate=3.)
    origin=integer-halo
    local_seed=np.asarray(seed)-origin
    ray_center=local_seed.copy()
    radii=np.arange(max(2.2,radius-1.3),radius+1.05,.075)
    chosen=None
    for _ in range(2):
        positions=ray_center[None,None]+DIRECTIONS[:,None]*radii[None,:,None]
        coords=np.stack([positions[...,1],positions[...,0]])
        dx=map_coordinates(gx,coords,order=3,mode="nearest",prefilter=True)
        dy=map_coordinates(gy,coords,order=3,mode="nearest",prefilter=True)
        response=-(dx*DIRECTIONS[:,0,None]+dy*DIRECTIONS[:,1,None])
        index=np.argmax(response,axis=1)
        strength=response[np.arange(48),index]
        useful=(index>0)&(index<len(radii)-1)&(strength>.12*np.max(strength))&(strength>.015)
        if useful.sum()<20:fail["reason"]="insufficient_rays";return fail
        ind=np.clip(index,1,len(radii)-2)
        m=response[np.arange(48),ind-1];c=response[np.arange(48),ind];p=response[np.arange(48),ind+1]
        denom=m-2*c+p
        fraction=np.divide(.5*(m-p),denom,out=np.zeros(48),where=abs(denom)>1e-9)
        fraction=np.clip(fraction,-1,1)
        rr=radii[ind]+.075*fraction
        points=ray_center+DIRECTIONS*rr[:,None]
        point_coords=np.stack([points[:,1],points[:,0]])
        nx=-map_coordinates(gx,point_coords,order=3,mode="nearest",prefilter=True)
        ny=-map_coordinates(gy,point_coords,order=3,mode="nearest",prefilter=True)
        normals=np.c_[nx,ny]
        normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-9)
        weights=np.clip(strength/np.median(strength[useful]),.3,2.)
        target_radius=radius if radius_anchor is None else radius_anchor
        radius_min,radius_max=(radius-.6,radius+.6) if radius_anchor is None else (radius_anchor-.22,radius_anchor+.22)
        candidates=[np.r_[ray_center,target_radius]]
        for triple in TRIPLES:
            if not useful[triple].all():continue
            model=circle_from_three(points[triple])
            if model is not None and radius_min<model[2]<radius_max and np.linalg.norm(model[:2]-local_seed)<1.5:
                candidates.append(model)
        best=None
        for model in candidates:
            vector=points-model[:2]
            residual=np.abs(np.linalg.norm(vector,axis=1)-model[2])
            normal_distance=np.abs(vector[:,0]*normals[:,1]-vector[:,1]*normals[:,0])
            inlier=useful&(residual<.35)&(normal_distance<1.0)
            # Nominal pupil radius is a weak tie-break, not a forced centroid.
            score=float(np.sum(weights[inlier]))-(.5 if radius_anchor is None else 16.)*abs(model[2]-target_radius)
            if best is None or score>best[0]:best=(score,model,inlier)
        if best is None or best[2].sum()<12:fail["reason"]="no_stable_arc";return fail
        active=best[2]
        fit=least_squares(lambda par:np.r_[
                          (np.linalg.norm(points[active]-par[:2],axis=1)-par[2])*np.sqrt(weights[active]),
                          .10*((points[active,0]-par[0])*normals[active,1]-(points[active,1]-par[1])*normals[active,0])*np.sqrt(weights[active])],
                          best[1],loss="soft_l1",f_scale=.08,max_nfev=30,
                          bounds=(np.r_[local_seed-1.6,radius_min-.01],np.r_[local_seed+1.6,radius_max+.01]))
        model=fit.x
        residual=np.linalg.norm(points-model[:2],axis=1)-model[2]
        vector=points-model[:2]
        normal_distance=np.abs(vector[:,0]*normals[:,1]-vector[:,1]*normals[:,0])
        active=useful&(abs(residual)<.40)&(normal_distance<1.1)
        quadrants=len(np.unique((np.arange(48)[active]//12)))
        active_angles=np.sort(ANGLES[active])
        arc_span=2*np.pi-np.max(np.diff(np.r_[active_angles,active_angles[0]+2*np.pi])) if len(active_angles) else 0.
        chosen=dict(xy=model[:2]+origin,valid=True,reason="valid",radius=float(model[2]),
                    rim_rms=float(np.sqrt(np.mean(residual[active]**2))),inlier_rays=int(active.sum()),
                    arc_quadrants=quadrants,arc_span_degrees=float(arc_span*180/np.pi),contrast=contrast,center_shift=float(np.linalg.norm(model[:2]-local_seed)))
        if active.sum()<12 or arc_span<2*np.pi/3 or chosen["center_shift"]>1.5:
            chosen["valid"]=False;chosen["reason"]="arc_coverage_or_bound";return chosen
        ray_center=model[:2]
    return chosen


def opposed_edge_center(image,seed,radius=4.,window_shift=(0,0),radius_anchor=None):
    """Fallback for adjoining/noncircular pupils: paired opposite edge locations.

    This measures edge centrosymmetry, not a light centroid. It is explicitly
    downweighted and is not an optical-axis identification under asymmetric
    clipping. A successful partial parent-rim fit always takes precedence.
    """
    integer=np.rint(seed).astype(int)+np.asarray(window_shift,int)
    x,y=integer;halo=10;h,w=image.shape
    fail=dict(xy=np.full(2,np.nan),valid=False,reason="opposed_edge_unsupported",radius=np.nan,
              rim_rms=np.nan,inlier_rays=0,arc_quadrants=0,arc_span_degrees=0.,contrast=np.nan,center_shift=np.nan,method="opposed_edge_fallback")
    if x-halo<0 or y-halo<0 or x+halo>=w or y+halo>=h:return fail
    patch=np.asarray(image[y-halo:y+halo+1,x-halo:x+halo+1],np.float64)
    if not np.isfinite(patch).all():return fail
    core=patch[5:16,5:16];contrast=float(np.percentile(core,95)-np.percentile(core,5))
    fail["contrast"]=contrast
    if contrast<1e-6:return fail
    patch=(patch-np.percentile(core,5))/contrast
    gx=gaussian_filter(patch,.65,order=(0,1),mode="nearest",truncate=3.)
    gy=gaussian_filter(patch,.65,order=(1,0),mode="nearest",truncate=3.)
    origin=integer-halo;current=np.asarray(seed)-origin
    radii=np.arange(max(2.2,radius-1.3),radius+1.15,.075)
    for _ in range(2):
        p=current[None,None]+DIRECTIONS[:,None]*radii[None,:,None]
        co=np.stack([p[...,1],p[...,0]])
        dx=map_coordinates(gx,co,order=3,mode="nearest")
        dy=map_coordinates(gy,co,order=3,mode="nearest")
        response=-(dx*DIRECTIONS[:,0,None]+dy*DIRECTIONS[:,1,None])
        index=response.argmax(1);strength=response[np.arange(48),index]
        useful=(index>0)&(index<len(radii)-1)&(strength>.12*strength.max())&(strength>.015)
        index=np.clip(index,1,len(radii)-2)
        left=response[np.arange(48),index-1];peak=response[np.arange(48),index];right=response[np.arange(48),index+1]
        denominator=left-2*peak+right
        offset=np.divide(.5*(left-right),denominator,out=np.zeros(48),where=abs(denominator)>1e-9)
        rr=radii[index]+.075*np.clip(offset,-1,1)
        points=current+DIRECTIONS*rr[:,None]
        middle=(points[:24]+points[24:])/2
        pair_radius=np.linalg.norm(points[:24]-points[24:],axis=1)/2
        normco=np.stack([points[:,1],points[:,0]])
        normals=-np.c_[map_coordinates(gx,normco,order=3,mode="nearest"),map_coordinates(gy,normco,order=3,mode="nearest")]
        normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-9)
        opposite=np.linalg.norm(normals[:24]+normals[24:],axis=1)
        target=radius if radius_anchor is None else radius_anchor
        valid=useful[:24]&useful[24:]&(abs(pair_radius-target)<.85)&(opposite<1.0)
        valid&=np.linalg.norm(middle-(np.asarray(seed)-origin),axis=1)<1.5
        if valid.sum()<6:return fail
        weights=np.minimum(strength[:24],strength[24:])[valid]
        mid=middle[valid];center=np.median(mid,axis=0)
        for _ in range(5):
            residual=np.linalg.norm(mid-center,axis=1)
            effective=weights/np.sqrt(1+(residual/.12)**2)
            center=np.sum(mid*effective[:,None],axis=0)/effective.sum()
        dispersion=float(np.sqrt(np.average(np.sum((mid-center)**2,axis=1),weights=weights)))
        if dispersion>.45:return fail
        current=center
    xy=current+origin
    return dict(xy=xy,valid=True,reason="valid_opposed_fallback",radius=float(np.median(pair_radius[valid])),
                rim_rms=dispersion,inlier_rays=int(valid.sum()*2),arc_quadrants=4,arc_span_degrees=180.,
                contrast=contrast,center_shift=float(np.linalg.norm(xy-seed)),method="opposed_edge_fallback")


def halo_edge_center(image,seed,radius=4.,window_shift=(0,0),radius_anchor=None):
    arc=halo_arc_center(image,seed,radius,window_shift,radius_anchor)
    arc["method"]="partial_parent_arc"
    if arc["valid"]:return arc
    fallback=opposed_edge_center(image,seed,radius,window_shift,radius_anchor)
    fallback["arc_failure_reason"]=arc["reason"]
    return fallback if fallback["valid"] else arc


def render_integrated(phase=(0.,0.),scenario="disk",exposure=1.,size=39,ss=12):
    """Area-integrate a blurred pupil on sensor pixels, including neighbor pupils."""
    yy,xx=np.mgrid[:size*ss,:size*ss]
    xx=(xx+.5)/ss-.5;yy=(yy+.5)/ss-.5
    center=np.array([size//2,size//2],float)+phase
    value=np.zeros_like(xx,dtype=float);own=None;aperture=None
    for j in (-1,0,1):
      for i in (-1,0,1):
        cx,cy=center+[i*9.,j*9.]
        x,y=xx-cx,yy-cy;r2=x*x+y*y
        shape=r2<3.9**2
        if scenario=="cat_eye":shape&=((x-2.8)**2+y*y<5.0**2)
        illumination=np.ones_like(x)
        if scenario in ("gradient","cat_eye"):
            illumination=1+.35*x/3.9-.20*y/3.9-.10*r2/3.9**2
        spot=shape*illumination
        value+=spot
        if i==j==0:own=spot.copy();aperture=shape.copy()
    value=gaussian_filter(value,.22*ss,mode="constant")
    image=8.+100*exposure*value.reshape(size,ss,size,ss).mean((1,3))
    intensity_centroid=np.array([(xx*own).sum()/own.sum(),(yy*own).sum()/own.sum()])
    aperture_centroid=np.array([(xx*aperture).sum()/aperture.sum(),(yy*aperture).sum()/aperture.sum()])
    return image.astype(np.float32),center,aperture_centroid,intensity_centroid


def synthetic(out,quick=False):
    out.mkdir(parents=True,exist_ok=True);rows=[]
    anchor_image,anchor_truth,_,_=render_integrated((0,0),"disk")
    radius_anchor=halo_edge_center(anchor_image,anchor_truth+[.2,-.16],3.9)["radius"]
    phase_values=np.linspace(-.45,.45,5 if quick else 9)
    for scenario in ("disk","gradient","cat_eye"):
      for py in phase_values:
       for px in phase_values:
        image,truth,aperture,intensity=render_integrated((px,py),scenario)
        seed=truth+[.20,-.16]
        for shift in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
            old,ok=circle_old(image,seed,shift)
            edge=halo_edge_center(image,seed,3.9,shift,radius_anchor)
            rows.append(dict(scenario=scenario,phase_x=px,phase_y=py,exposure=1.,window_shift_x=shift[0],window_shift_y=shift[1],
                             old_valid=ok,edge_valid=edge["valid"],old_error_px=float(np.linalg.norm(old-truth)) if ok else None,
                             edge_error_px=float(np.linalg.norm(edge["xy"]-truth)) if edge["valid"] else None,
                             old_dx=float(old[0]-truth[0]) if ok else None,old_dy=float(old[1]-truth[1]) if ok else None,
                             edge_dx=float(edge["xy"][0]-truth[0]) if edge["valid"] else None,
                             edge_dy=float(edge["xy"][1]-truth[1]) if edge["valid"] else None,
                             clipped_aperture_centroid_error=float(np.linalg.norm(aperture-truth)),
                             intensity_centroid_error=float(np.linalg.norm(intensity-truth)),
                             reason=edge["reason"],rim_rms=edge["rim_rms"],inlier_rays=edge["inlier_rays"]))
    exposure_rows=[]
    for scenario in ("disk","gradient","cat_eye"):
      for e in (.3,.6,1.,1.8):
        image,truth,_,_=render_integrated((.33,-.27),scenario,e)
        old,ok=circle_old(image,truth+[.2,-.16]);edge=halo_edge_center(image,truth+[.2,-.16],3.9,radius_anchor=radius_anchor)
        exposure_rows.append(dict(scenario=scenario,exposure=e,old_valid=ok,edge_valid=edge["valid"],
                                  old_error_px=float(np.linalg.norm(old-truth)) if ok else None,
                                  edge_error_px=float(np.linalg.norm(edge["xy"]-truth)) if edge["valid"] else None))
    summaries=[]
    for scenario in ("disk","gradient","cat_eye"):
        r=[x for x in rows if x["scenario"]==scenario]
        common=[x for x in r if x["old_valid"] and x["edge_valid"]]
        nominal=[x for x in common if x["window_shift_x"]==x["window_shift_y"]==0]
        translations={"old":[],"edge":[]}
        for px in phase_values:
          for py in phase_values:
            same=[x for x in r if x["phase_x"]==px and x["phase_y"]==py]
            zero=next(x for x in same if x["window_shift_x"]==x["window_shift_y"]==0)
            for method in ("old","edge"):
                if zero[method+"_valid"]:
                    translations[method].extend(np.hypot(x[method+"_dx"]-zero[method+"_dx"],x[method+"_dy"]-zero[method+"_dy"]) for x in same if x[method+"_valid"])
        summaries.append(dict(scenario=scenario,requested=len(r),old_valid=sum(x["old_valid"] for x in r),
                              edge_valid=sum(x["edge_valid"] for x in r),common=len(common),
                              old_common_error=q([x["old_error_px"] for x in common]),
                              edge_common_error=q([x["edge_error_px"] for x in common]),
                              nominal_window_common=len(nominal),old_nominal_window_error=q([x["old_error_px"] for x in nominal]),
                              edge_nominal_window_error=q([x["edge_error_px"] for x in nominal]),
                              old_window_translation_change=q(translations["old"]),edge_window_translation_change=q(translations["edge"]),
                              edge_signed_bias_xy=[float(np.mean([x["edge_dx"] for x in nominal])),float(np.mean([x["edge_dy"] for x in nominal]))] if nominal else None,
                              aperture_centroid_error=q([x["clipped_aperture_centroid_error"] for x in r]),
                              intensity_centroid_error=q([x["intensity_centroid_error"] for x in r])))
    result=dict(protocol="Known parent pupil center, pixel-area integrated12x12, blur.22px, nine neighboring9px-pitch cells; fixed seed offset(.2,-.16); five integer window placements; no scene data.",
                scenarios=summaries,exposure_check=exposure_rows,edge_radius_anchor_from_separate_phase0_disk=radius_anchor,
                boundary="Synthetic aperture model only. Partial-circle physical center may remain ambiguous in real aberrated/cat-eye pupils. Parent aperture center differs from clipped area/intensity centroid.")
    dump(out/"synthetic_summary.json",result);csvwrite(out/"synthetic_per_case.csv",rows)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return result


def sample_grid(ideal,nr=61,nc=81):
    h,w=ideal.shape[:2]
    r=np.unique(np.rint(np.linspace(3,h-4,nr)).astype(int));c=np.unique(np.rint(np.linspace(3,w-4,nc)).astype(int))
    rr,cc=np.meshgrid(r,c,indexing="ij");rc=np.c_[rr.ravel(),cc.ravel()]
    return ideal[rr,cc].reshape(-1,2)[:,::-1].astype(float),rc


def normalized_rc(rc,shape):
    return rc[:,::-1]/(np.array(shape[::-1])-1)*2-1


def polynomial_basis(xy):
    x,y=xy.T
    return np.c_[np.ones(len(x)),x,y,x*x,x*y,y*y,x**3,x*x*y,x*y*y,y**3]


def bilinear_basis(xy,hw=(9,11)):
    h,w=hw;p=np.clip((xy+1)/2*np.array([w-1,h-1]),0,np.array([w-1,h-1])-1e-8)
    ix,iy=np.floor(p).astype(int).T;fx,fy=(p-np.floor(p)).T
    B=np.zeros((len(p),h*w))
    for dx,dy,z in ((0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),(0,1,(1-fx)*fy),(1,1,fx*fy)):
        B[np.arange(len(p)),(iy+dy)*w+ix+dx]=z
    return B


def fit_geometry(normalized,delta,valid,weights,kind):
    B=polynomial_basis(normalized) if kind=="edge_cubic" else bilinear_basis(normalized)
    penalty=None
    if kind!="edge_cubic":
        h,w=9,11;ls=[]
        for j in range(h):
          for i in range(w):
            for dy,dx in ((0,1),(1,0)):
                if j+dy<h and i+dx<w:
                    z=np.zeros(h*w);z[j*w+i]=1;z[(j+dy)*w+i+dx]=-1;ls.append(z)
        penalty=np.array(ls)*np.sqrt(.025/len(ls))
    active=np.flatnonzero(valid)
    base=np.clip(weights[active],.2,2.)
    robust=np.ones(len(active))
    for _ in range(6):
        weight=np.sqrt(base*robust/len(active))
        design=B[active]*weight[:,None];target=delta[active]*weight[:,None]
        if penalty is not None:
            design=np.vstack([design,penalty]);target=np.vstack([target,np.zeros((len(penalty),2))])
        coeff=np.linalg.lstsq(design,target,rcond=1e-10)[0]
        residual=np.linalg.norm(B[active]@coeff-delta[active],axis=1)
        robust=1/np.sqrt(1+(residual/.10)**2)
    return B@coeff,coeff


def evaluate_grid(coeff,kind,shape):
    h,w=shape;result=np.empty((h,w,2),np.float32)
    for start in range(0,h,64):
        stop=min(h,start+64);rr,cc=np.mgrid[start:stop,:w]
        normalized=normalized_rc(np.c_[rr.ravel(),cc.ravel()],shape)
        B=polynomial_basis(normalized) if kind=="edge_cubic" else bilinear_basis(normalized)
        result[start:stop]=(B@coeff).reshape(stop-start,w,2)[:,:,::-1]
    return result


def selected_exposures(date):
    prior=RUNS_ROOT / 'calibration/20261010_flatfield_lattice_e39/white'/date
    source=json.loads((prior.parent/(date+"_summary.json")).read_text())
    a=np.load(prior/"sampled_input.npz",allow_pickle=False)
    center=(a["y_raw"][:,a["sampler_raw_pixel_index"][40]]*a["sampler_weights"][40]).sum(-1)
    med=np.median(center,axis=1)
    chosen=[]
    for target in (45,110,185):
        index=int(np.argmin(abs(med-target)))
        if index not in chosen:chosen.append(index)
    return [dict(path=source["source"]["exposure_paths"][i],label=source["source"]["exposure_values"][i],
                 selection_center_median_dn=float(med[i]),target="fixed45/110/185DN nearest central White median, no scene criterion") for i in chosen]


def batch_centers(image,seeds,radius,qualification=False,radius_anchor=None):
    rows=[]
    for i,seed in enumerate(seeds):
        integer=np.rint(seed).astype(int);x,y=integer
        patch=np.asarray(image[y-5:y+6,x-5:x+6])
        eligible=patch.shape==(11,11) and np.isfinite(patch).all() and np.ptp(patch)>2 and np.max(patch)>10 and np.max(patch)<250 if qualification else True
        old,ok=circle_old(image,seed)
        edge=halo_edge_center(image,seed,radius,radius_anchor=radius_anchor)
        if not eligible:edge["valid"]=False;edge["reason"]="shared_DN_or_patch_qualification";ok=False
        rows.append(dict(index=i,old_xy=old,old_valid=ok,**edge))
    return rows


def candidate_index(out):
    entries=[]
    for date in DATES:
        candidates=[]
        for kind,name in (("edge_cubic","halo_smooth_current"),("edge_constrained9x11","halo_constrained_current")):
            path=out/date/(kind+"_centers_yx0.npy")
            candidates.append(dict(name=name,grid_yx0_path=str(path),nan_fill="reject",role="candidate",metadata_path=str(out/date/"summary.json"),
                                   status="ready" if path.is_file() else "pending",sha256=hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None))
        entries.append(dict(dataset=date,candidates=candidates))
    index=dict(datasets=entries,version="v2_opposed_edge_fallback",coordinates="native raw YX0, same savedideal global identity; no flip/crop",scene_selection_used=False)
    dump(out/"candidate_index.json",index)
    if out.name=="v2":dump(out.parent/"candidate_index.json",index)


def dataset_run(date,out,nr=61,nc=81,validate=True):
    start=time.time();folder=out/date;folder.mkdir(parents=True,exist_ok=True)
    if any((folder/(kind+"_centers_yx0.npy")).exists() for kind in ("edge_cubic","edge_constrained9x11")):
        raise FileExistsError("Frozen candidate grid exists; use --phase validate. Algorithm changes require another explicit version.")
    config=load_config("configs.dataset_"+date);assets=config["paths"]["raw_calib"]["asset_dir"]
    ideal=np.load(assets/"mla_centers_ideal.npy");saved_local=np.load(assets/"mla_centers_local.npy")
    slope=read_image(assets/"slope_map.tif")
    seeds,rc=sample_grid(ideal,nr,nc);normalized=normalized_rc(rc,ideal.shape[:2])
    pitch=float(np.median(np.linalg.norm(np.diff(ideal,axis=1),axis=-1)))
    radius=.5*pitch
    central=np.flatnonzero(np.max(abs(normalized),axis=1)<.18)
    free=[halo_edge_center(slope,seeds[i],radius) for i in central]
    anchor_values=[r["radius"] for r in free if r["valid"] and r["inlier_rays"]>=12]
    if len(anchor_values)<12:raise ValueError("Insufficient central rim radius anchor")
    radius_anchor=float(np.median(anchor_values))
    observations=batch_centers(slope,seeds,radius,radius_anchor=radius_anchor)
    edge=np.array([r["xy"] for r in observations]);valid=np.array([r["valid"] for r in observations])
    old=np.array([r["old_xy"] for r in observations]);old_valid=np.array([r["old_valid"] for r in observations])
    quality=np.array([r["inlier_rays"] for r in observations])/48/np.maximum(np.array([r["rim_rms"] for r in observations]),.04)
    quality*=np.array([.25 if r["method"]=="opposed_edge_fallback" else 1. for r in observations])
    quality=np.clip(quality/np.median(quality[valid]),.2,2.)
    delta=edge-seeds
    full_candidates={};models={};cross=[]
    for kind in ("edge_cubic","edge_constrained9x11"):
        predicted,coeff=fit_geometry(normalized,delta,valid,quality,kind)
        field=evaluate_grid(coeff,kind,ideal.shape[:2])
        grid=ideal.astype(np.float32)+field
        path=folder/(kind+"_centers_yx0.npy");np.save(path,grid)
        models[kind]=dict(path=str(path),definition="same rim observations; robust cubic" if kind=="edge_cubic" else "same rim observations; fixed9x11 bilinear grid with neighbor penalty.025",
                          max_displacement=q(np.linalg.norm(field,axis=-1)),coeff=coeff,
                          fitted_proxy_residual=q(np.linalg.norm(predicted[valid]-delta[valid],axis=1)))
        full_candidates[kind]=(predicted+seeds,grid)
        for fold in range(5):
            test=(rc[:,0]+2*rc[:,1])%5==fold;train=valid&~test
            pred,_=fit_geometry(normalized,delta,train,quality,kind)
            scored=valid&test
            cross.append(dict(dataset=date,kind=kind,fold=fold,train_cells=int(train.sum()),test_cells=int(scored.sum()),
                              heldout_same_edge_proxy_error=q(np.linalg.norm(pred[scored]-delta[scored],axis=1))))
    packet=dict(cell_rc=rc,seed_xy=seeds,edge_xy=edge,edge_valid=valid,old_xy=old,old_valid=old_valid,
                radius=np.array([r["radius"] for r in observations]),rim_rms=np.array([r["rim_rms"] for r in observations]),
                inlier_rays=np.array([r["inlier_rays"] for r in observations]),reason=np.array([r["reason"] for r in observations]),method=np.array([r["method"] for r in observations]))
    np.savez_compressed(folder/"slope_sparse_observations.npz",**packet)
    details=[]
    for i,r in enumerate(observations):
        details.append(dict(dataset=date,cell_row=int(rc[i,0]),cell_col=int(rc[i,1]),seed_x=float(seeds[i,0]),seed_y=float(seeds[i,1]),
                            edge_x=float(edge[i,0]),edge_y=float(edge[i,1]),edge_valid=bool(valid[i]),old_x=float(old[i,0]),old_y=float(old[i,1]),old_valid=bool(old_valid[i]),
                            reason=r["reason"],method=r["method"],radius=r["radius"],rim_rms=r["rim_rms"],inlier_rays=r["inlier_rays"],arc_quadrants=r["arc_quadrants"]))
    csvwrite(folder/"slope_sparse_observations.csv",details)
    # Publish executable candidate grids before the additional White checks.
    preliminary=dict(dataset=date,status="candidate_ready_validation_in_progress",grid_shape_yx2=list(ideal.shape),requested_cells=len(seeds),
                     valid_edge_cells=int(valid.sum()),valid_old_circle11_cells=int(old_valid.sum()),common=int((valid&old_valid).sum()),
                     radius_nominal_px=radius,edge_radius_anchor_px=radius_anchor,edge_radius_anchor_cells=len(anchor_values),
                     edge_radius_boundary="Median valid full-pupil rim radius in central18% normalized field; constrained per-cell±.23px. Aperture-size change/elliptical deformation beyond this is not identified.",
                     source_slope=str(assets/"slope_map.tif"),models=models,spatial_proxy_crossvalidation=cross,
                     coordinates="native raw sensor YX0, exact original global array identity/shape; no flip, crop or row/col reassignment",elapsed_s=time.time()-start)
    dump(folder/"summary.json",preliminary)
    candidate_index(out)
    print(json.dumps(dict(dataset=date,candidate_ready={k:v["path"] for k,v in models.items()},valid=int(valid.sum()),requested=len(seeds),seconds=time.time()-start)),flush=True)
    if not validate:return preliminary
    validation=[];exp=selected_exposures(date)
    vseeds,vrc=sample_grid(ideal,31,41)
    predictions={k:g[vrc[:,0],vrc[:,1],::-1] for k,(_,g) in full_candidates.items()}
    predictions["saved_ideal"]=vseeds
    predictions["saved_local"]=saved_local[vrc[:,0],vrc[:,1],::-1].astype(float)
    for e in exp:
        image=read_image(e["path"]);obs=batch_centers(image,vseeds,radius,qualification=True,radius_anchor=radius_anchor)
        exy=np.array([r["xy"] for r in obs]);ev=np.array([r["valid"] for r in obs]);oxy=np.array([r["old_xy"] for r in obs]);ov=np.array([r["old_valid"] for r in obs])
        common=ev&ov&np.isfinite(predictions["saved_local"]).all(1)
        for model,pred in predictions.items():
            validation.append(dict(dataset=date,exposure_label=e["label"],path=e["path"],model=model,requested=len(vseeds),
                                   edge_valid=int(ev.sum()),old_valid=int(ov.sum()),common=int(common.sum()),
                                   distance_to_cross_exposure_edge_proxy=q(np.linalg.norm(pred[common]-exy[common],axis=1)),
                                   distance_to_old_circle11_proxy=q(np.linalg.norm(pred[common]-oxy[common],axis=1)),
                                   boundary="White exposure independent of final scene evaluation, but stored slope may have used this exposure. Repeatability/proxy agreement, not absolute center accuracy or full radiometric train-only calibration."))
        np.savez_compressed(folder/("white_label"+str(e["label"])+"_validation.npz"),cell_rc=vrc,edge_xy=exy,edge_valid=ev,old_xy=oxy,old_valid=ov,common=common)
        del image;gc.collect()
    reasons={s:int(np.sum(packet["reason"]==s)) for s in np.unique(packet["reason"])}
    comparisons={}
    common=valid&old_valid&np.isfinite(saved_local[rc[:,0],rc[:,1]]).all(1)
    for label,xy in (("saved_ideal",seeds),("saved_local",saved_local[rc[:,0],rc[:,1],::-1]),("rerun_circle11",old)):
        comparisons[label]=q(np.linalg.norm(edge[common]-xy[common],axis=1))
    # Full-grid spacing/jacobian checks enforce index continuity, not optical truth.
    for kind,(_,grid) in full_candidates.items():
        horizontal=np.diff(grid,axis=1);vertical=np.diff(grid,axis=0)
        jac=horizontal[:-1,:,1]*vertical[:,:-1,0]-horizontal[:-1,:,0]*vertical[:,:-1,1]
        models[kind]["geometry_checks"]=dict(all_finite=bool(np.isfinite(grid).all()),positive_index_orientation=bool(np.all(jac>0)),
                                            horizontal_pitch=q(np.linalg.norm(horizontal,axis=-1)),vertical_pitch=q(np.linalg.norm(vertical,axis=-1)))
    preliminary.update(status="completed",models=models,reason_counts=reasons,common_slope_comparisons=comparisons,
                        selected_White_exposures=exp,White_validation=validation,elapsed_s=time.time()-start,
                        selection="Both fixed candidate parameterizations retained; never selected by scene error. Spatial CV targets the same edge proxy and is not physical truth.",
                        boundary="Parent aperture rim center estimate; generic aberrated pupil optical axis is not identified. Failed sparse cells remain in denominator; full-grid predictions are regularized interpolation/extrapolation, not individually measured centers.")
    dump(folder/"summary.json",preliminary);dump(folder/"White_validation.json",validation)
    print(json.dumps(dict(dataset=date,completed=True,seconds=time.time()-start)),flush=True)
    del slope;gc.collect()
    return preliminary


def validate_existing(date,out):
    """Additional White checks; exported frozen candidate arrays never change."""
    folder=out/date
    summary=json.loads((folder/"summary.json").read_text())
    config=load_config("configs.dataset_"+date);assets=config["paths"]["raw_calib"]["asset_dir"]
    ideal=np.load(assets/"mla_centers_ideal.npy");local=np.load(assets/"mla_centers_local.npy")
    a=np.load(folder/"slope_sparse_observations.npz",allow_pickle=False)
    common=a["edge_valid"]&a["old_valid"]&np.isfinite(local[a["cell_rc"][:,0],a["cell_rc"][:,1]]).all(1)
    summary["reason_counts"]={str(s):int(np.sum(a["reason"]==s)) for s in np.unique(a["reason"])}
    summary["common_slope_comparisons"]={k:q(np.linalg.norm(a["edge_xy"][common]-xy[common],axis=1)) for k,xy in (
        ("saved_ideal",a["seed_xy"]),("saved_local",local[a["cell_rc"][:,0],a["cell_rc"][:,1],::-1]),("rerun_circle11",a["old_xy"]))}
    seeds,rc=sample_grid(ideal,31,41);predictions=dict(saved_ideal=seeds,saved_local=local[rc[:,0],rc[:,1],::-1])
    for kind,model in summary["models"].items():
        grid=np.load(resolve_runtime_path(model["path"]));predictions[kind]=grid[rc[:,0],rc[:,1],::-1]
        dx=np.diff(grid,axis=1);dy=np.diff(grid,axis=0)
        jac=dx[:-1,:,1]*dy[:,:-1,0]-dx[:-1,:,0]*dy[:,:-1,1]
        model["geometry_checks"]=dict(all_finite=bool(np.isfinite(grid).all()),positive_index_orientation=bool(np.all(jac>0)),
                                      horizontal_pitch=q(np.linalg.norm(dx,axis=-1)),vertical_pitch=q(np.linalg.norm(dy,axis=-1)))
        model["sha256"]=hashlib.sha256(resolve_runtime_path(model["path"]).read_bytes()).hexdigest()
    validation=[];exp=selected_exposures(date)
    for e in exp:
        image=read_image(e["path"]);obs=batch_centers(image,seeds,summary["radius_nominal_px"],qualification=True,radius_anchor=summary["edge_radius_anchor_px"])
        edge=np.array([r["xy"] for r in obs]);ev=np.array([r["valid"] for r in obs]);old=np.array([r["old_xy"] for r in obs]);ov=np.array([r["old_valid"] for r in obs])
        cm=ev&ov&np.isfinite(predictions["saved_local"]).all(1)
        for name,pred in predictions.items():
            validation.append(dict(dataset=date,model=name,exposure_label=e["label"],path=e["path"],requested=len(seeds),edge_valid=int(ev.sum()),old_valid=int(ov.sum()),common=int(cm.sum()),
                                   distance_to_cross_exposure_edge_proxy=q(np.linalg.norm(pred[cm]-edge[cm],axis=1)),
                                   distance_to_old_circle11_proxy=q(np.linalg.norm(pred[cm]-old[cm],axis=1)),
                                   boundary="Stored slope may have used this exposure. Cross-exposure repeatability/proxy agreement, not optical-center truth or full frontend train-only calibration."))
        np.savez_compressed(folder/("white_label"+str(e["label"])+"_validation.npz"),cell_rc=rc,edge_xy=edge,edge_valid=ev,old_xy=old,old_valid=ov,common=cm)
        print(json.dumps(dict(dataset=date,validation_exposure=e["label"],common=int(cm.sum()),requested=len(seeds))),flush=True)
        del image;gc.collect()
    summary.update(status="completed",selected_White_exposures=exp,White_validation=validation,
                   selection="Both predeclared geometries retained. Additional validation does not rewrite the frozen grids or use scene errors.",
                   boundary="Partial parent aperture-rim estimate, not a certified optical axis. Sparse failures remain in denominators; dense cells are regularized predictions, not individually measured centers.")
    dump(folder/"summary.json",summary);dump(folder/"White_validation.json",validation)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("synthetic","datasets","candidates","validate","all"),default="all")
    p.add_argument("--datasets",nargs="+",default=list(DATES),choices=DATES)
    p.add_argument("--rows",type=int,default=61);p.add_argument("--cols",type=int,default=81)
    p.add_argument("--quick-synthetic",action="store_true")
    args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True);runout=OUT/"v2";runout.mkdir(exist_ok=True);cv2.setNumThreads(1);threadpool_limits(limits=1)
    if args.phase in ("synthetic","all"):synthetic(runout/"synthetic",args.quick_synthetic)
    if args.phase in ("datasets","candidates","validate","all"):
        candidate_index(runout)
        results=[validate_existing(d,runout) if args.phase=="validate" else dataset_run(d,runout,args.rows,args.cols,validate=args.phase!="candidates") for d in args.datasets]
        dump(runout/"summary.json",dict(results=results,reuse="1031 reuses1222 source grid with its own downstream flip/crop; not independent White.0604 reuses0526_2.",production_assets_modified=False))


if __name__=="__main__":main()
