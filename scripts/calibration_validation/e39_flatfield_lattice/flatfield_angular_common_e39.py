"""E39 derived angular-range comparison on identical source point identities.

No training is rerun. The main mask intersects every saved variant, curve/field
state and radius1..4, requiring valid observations and finite positive inverse
predictions. A separate observation-only mask supports reference-free residual
checks without inverse selection. All support losses remain in the ledger.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import wilcoxon

import scripts.calibration_validation.common.flatfield_scene_e39 as scene
from scripts.calibration_validation.common.texture_sl_corner_bridge import sample_field

ROOT = scene.ROOT
OUT = ROOT / "angular_common"
DATASETS = ["20251031", "20251222", "20260524", "20260526", "20260526_2"]
STATES = ["curve", "field"]
RADII = [1, 2, 3, 4]
METRICS = ["mae_mm", "bias_mm", "reference_forward_component_rms_px",
           "self_forward_component_rms_px", "along_dispersion_rms_px_per_step",
           "transverse_rms_px", "view_MAD_px_per_step",
           "self_forward_per_step_component_rms_px_per_step", "transverse_per_step_rms_px_per_step"]


def load_packet(path):
    with np.load(path, allow_pickle=False) as source:
        return {k: source[k] for k in source.files}


def stats(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(n=0, mean=None, median=None, p95=None, rms=None)
    return dict(n=len(values), mean=float(values.mean()), median=float(np.median(values)),
                p95=float(np.quantile(values, .95)), rms=float(np.sqrt(np.mean(values**2))))


def audit_decoder_replay(dataset, key, out):
    """True source RAW decoding, all12 labels, checker coordinates and stats."""
    cv2.setNumThreads(4)
    out = Path(out) / "audit"
    out.mkdir(parents=True, exist_ok=True)
    path = ROOT / "scene" / dataset / key.split("/")[0] / (key.split("/")[1]+"_observations.npz")
    packet = load_packet(path)
    if int(packet.get("variant_order_version", 0)) != 2:
        raise ValueError("Wait for actual repaired v2 packet; do not score or silently repair old input")
    if str(packet["set_type"]) != "checker":
        raise ValueError("This replay intentionally validates nonempty checker observations")
    names = list(packet["variants"].astype(str))
    if names != scene.NAMES:
        raise ValueError("Expected the main12-variant protocol")
    source = load_packet(scene.E38 / "inputs" / dataset / "corner_packet.npz")
    keys = list(source["frame_keys"].astype(str))
    selected = source["corner_frame_index"] == keys.index(key)
    original_side = source["side_xy"][:, selected].astype(np.float32)
    raw = cv2.imread(str(packet["source_raw_path"]), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise ValueError("Source RAW unavailable for real decoder replay")
    raw = raw.astype(np.float32)
    decoder = scene.Decoder(dataset, ["ideal", "local", "smooth"])
    scale = float(packet["output_scale"])
    rows = []
    observations = []
    reconstructed_stats = []
    for lattice in ["ideal", "local", "smooth"]:
        current, base, _ = decoder.process(raw, lattice, "current")
        for ll, policy in scene.VARIANTS:
            if ll != lattice:
                continue
            name = lattice+"__"+policy
            vi = names.index(name)
            images = current if policy == "current" else decoder.process(raw, lattice, policy, base)[0]
            image_stat = np.array([float(np.mean(images < 0)), float(np.mean(images > scale)),
                                   decoder.gain_p99[(lattice, policy)], 0.])
            reconstructed_stats.append((vi, image_stat))
            corner_xy, corner_valid = [], []
            for uv in scene.UV:
                which = np.flatnonzero(np.all(source["uv_vu"] == uv, axis=1))
                if len(which):
                    initial = original_side[int(which[0])]
                else:
                    short = uv/max(abs(uv))*2
                    anchor = int(np.flatnonzero(np.all(source["uv_vu"] == short, axis=1))[0])
                    initial = original_side[4] + (original_side[anchor]-original_side[4])*(max(abs(uv))/2)
                p = int(np.flatnonzero(np.all(scene.UV == uv, axis=1))[0])
                xy, valid = scene.refine(images[p]/scale, initial)
                corner_xy.append(xy);corner_valid.append(valid)
            corner_xy, corner_valid = np.asarray(corner_xy), np.asarray(corner_valid)
            error = float(np.max(abs(corner_xy-packet["corner_xy"][vi])))
            stat_error = float(np.max(abs(image_stat-packet["image_statistics"][vi])))
            rows.append(dict(variant=name,corner_xy_max_difference_px=error,
                             corner_valid_identical=bool(np.array_equal(corner_valid,packet["corner_valid"][vi])),
                             image_statistics_max_difference=stat_error,
                             valid_corner_view_pairs=int(corner_valid.sum())))
            observations.append((vi, corner_xy))
    maximum = max(r["corner_xy_max_difference_px"] for r in rows)
    maximum_stats = max(r["image_statistics_max_difference"] for r in rows)
    valid_same = all(r["corner_valid_identical"] for r in rows)
    # Native OpenCV deterministic replay is expected to be exact. A mismatch is
    # an audit failure; it must not be absorbed by an image-dependent tolerance.
    if maximum != 0 or maximum_stats != 0 or not valid_same:
        status = "failed"
    else:
        status = "passed"
    v1_actual = [l+"__"+p for l in ["ideal", "local", "smooth"] for ll,p in scene.VARIANTS if ll == l]
    result = dict(status=status,dataset=dataset,key=key,packet=str(path),
                  variant_order_version=int(packet["variant_order_version"]),
                  source_raw_path=str(packet["source_raw_path"]),
                  published_order=names,v1_actual_lattice_first_order=v1_actual,
                  expected_repair_indices=[v1_actual.index(n) for n in names],
                  checked_nonempty_observations="all12 variants x17views x archived source checker corner IDs",
                  checked_fields=["corner_xy", "corner_valid", "image_statistics"],
                  variant_axis_code_review_fields=scene.OBSERVATION_VARIANT_FIELDS,
                  max_corner_xy_difference_px=maximum,max_image_statistics_difference=maximum_stats,
                  all_corner_valid_identical=valid_same,variants=rows,
                  annex="separate5-variant protocol already lattice-first ordered; this actual replay tests main12 only")
    scene.dump(out / "decoder_replay.json", result)
    scene.write_csv(out / "decoder_replay_variants.csv", rows)
    if status != "passed":
        raise AssertionError("True Decoder replay disagrees with repaired labels; inspect audit/decoder_replay.json")
    return result


def mean_or_none(value):
    return float(np.mean(value)) if np.size(value) else None


def frame_fold(dataset,key,kind,original_keys,source_frames):
    if kind == "checker":
        return original_keys.index(key)%5
    group=key.split("/")[0]
    roster=sorted(f["key"] for f in source_frames if f["dataset"]==dataset and
                  f["set_type"]=="real" and f["group"]==group)
    return roster.index(key)%5


def prepare_frame(packet,fits,fold):
    names=list(packet["variants"].astype(str))
    kind=str(packet["set_type"])
    uv=np.asarray(packet["uv_vu"],float)[scene.SIDES,::-1]
    z=np.asarray(packet["corner_depth_mm"] if kind=="checker" else packet["depth_mm"],float)
    center=packet["corner_xy"][:,scene.CENTER] if kind=="checker" else packet["center_xy"]
    side=packet["corner_xy"][:,scene.SIDES] if kind=="checker" else packet["side_xy"][:,scene.SIDES]
    ok=packet["corner_valid"][:,scene.SIDES]&packet["corner_valid"][:,scene.CENTER,None] \
        if kind=="checker" else packet["valid"][:,scene.SIDES]
    ok=ok & np.isfinite(side).all(-1) & np.isfinite(center).all(-1)[:,None]
    valid_z=np.isfinite(z)&(z>0)
    selected={r:np.max(abs(uv),axis=1)<=r for r in RADII}
    observed_eligible={r:np.all(ok[:,selected[r]],axis=1) for r in RADII}
    observation_common=np.all(observed_eligible[4],axis=0)
    inverse_common=observation_common&valid_z
    variant_inverse_common=observed_eligible[4]&valid_z[None]
    variant_radius_common={r:observed_eligible[r]&valid_z[None] for r in RADII}
    specific_common={r:np.all(observed_eligible[r],axis=0)&valid_z for r in RADII}
    states={}
    uv_norm2=np.sum(uv**2,axis=1)
    for vi,name in enumerate(names):
        for state in STATES:
            prefix=name+"__fold"+str(fold)+"__"+state
            a,c=float(fits[prefix+"__A"]),float(fits[prefix+"__C"])
            field=fits[prefix+"__field"]
            # Nonfinite failed observations are retained as failures; do not let
            # their coordinates enter integer grid indices before masking.
            safe_side=np.where(np.isfinite(side[vi]),side[vi],0.)
            corrected=side[vi]-center[vi,None]-sample_field(field,safe_side,packet["image_shape_hw"])
            d=np.sum(corrected*uv[:,None],axis=-1)/uv_norm2[:,None]
            states[(vi,state)]=dict(A=a,C=c,corrected=corrected,d=d,predictions={})
            for radius,views in selected.items():
                mean=d[views].mean(0)
                with np.errstate(divide="ignore",invalid="ignore",over="ignore"):
                    pred=a/(mean-c)
                positive=np.isfinite(pred)&(pred>0)
                states[(vi,state)]["predictions"][radius]=pred
                inverse_common &= positive
                specific_common[radius] &= positive
                variant_inverse_common[vi] &= positive
                variant_radius_common[radius][vi] &= positive
    return dict(names=names,kind=kind,uv=uv,z=z,center=center,side=side,ok=ok,valid_z=valid_z,
                selected=selected,observed_eligible=observed_eligible,
                observation_common=observation_common,inverse_common=inverse_common,
                variant_observation_common=observed_eligible[4],variant_inverse_common=variant_inverse_common,
                variant_radius_specific_common=variant_radius_common,
                radius_specific_common=specific_common,states=states)


def reference_free_metrics(state,uv,views,mask):
    corrected=state["corrected"][views][:,mask]
    d=state["d"][views][:,mask]
    if not mask.any():
        return {key:None for key in ["self_forward_component_rms_px","along_dispersion_rms_px_per_step",
                                    "transverse_rms_px","view_MAD_px_per_step",
                                    "self_forward_per_step_component_rms_px_per_step","transverse_per_step_rms_px_per_step"]}
    mean=d.mean(0)
    residual=corrected-mean[None,:,None]*uv[views,None]
    unit=uv[views]/np.linalg.norm(uv[views],axis=1)[:,None]
    transverse=np.stack([-unit[:,1],unit[:,0]],-1)
    step=np.linalg.norm(uv[views],axis=1)
    transverse_values=np.sum(corrected*transverse[:,None],axis=-1)
    return dict(self_forward_component_rms_px=float(np.sqrt(np.mean(residual**2))),
                along_dispersion_rms_px_per_step=float(np.sqrt(np.mean((d-mean[None])**2))),
                transverse_rms_px=float(np.sqrt(np.mean(transverse_values**2))),
                view_MAD_px_per_step=float(np.median(abs(d-np.median(d,axis=0)))),
                self_forward_per_step_component_rms_px_per_step=float(np.sqrt(np.mean((residual/step[:,None,None])**2))),
                transverse_per_step_rms_px_per_step=float(np.sqrt(np.mean((transverse_values/step[:,None])**2))))


def evaluate_dataset(dataset,out,source_frames):
    folder=ROOT/"scene"/dataset
    summary=scene.load(folder/"summary.json")
    fits=load_packet(folder/"fits.npz")
    original=load_packet(scene.E38/"inputs"/dataset/"corner_packet.npz")
    original_keys=list(original["frame_keys"].astype(str))
    paths=sorted(folder.glob("*/*_observations.npz"))
    expected={f["key"] for f in source_frames if f["dataset"]==dataset and
              (f["set_type"]=="real" or f["key"] in original_keys)}
    actual={p.parent.name+"/"+p.stem.removesuffix("_observations") for p in paths}
    if actual!=expected:
        raise ValueError(f"{dataset}: not a complete repaired source roster")
    rows=[];coverage=[];reference_free=[];frame_coverage=[]
    mask_root=out/"masks"/dataset
    mask_root.mkdir(parents=True,exist_ok=True)
    for path in paths:
        packet=load_packet(path)
        if int(packet.get("variant_order_version",0))!=2:
            raise ValueError(f"Unrepaired main packet {path}")
        if list(packet["variants"].astype(str))!=scene.NAMES or not np.array_equal(packet["uv_vu"],scene.UV):
            raise ValueError("Variant or angular protocol differs from main12 x17")
        key,kind=str(packet["key"]),str(packet["set_type"])
        fold=frame_fold(dataset,key,kind,original_keys,source_frames)
        derived=prepare_frame(packet,fits,fold)
        global_mask=derived["inverse_common"]
        obs_mask=derived["observation_common"]
        z,uv=derived["z"],derived["uv"]
        frame_coverage.append(dict(dataset=dataset,key=key,set_type=kind,fold=fold,
                                   requested_points=len(z),valid_reference_points=int(derived["valid_z"].sum()),
                                   observation_common_all_radii_points=int(obs_mask.sum()),
                                   positive_inverse_common_all_radii_points=int(global_mask.sum()),
                                   inverse_or_reference_loss_from_observation_common=int(np.sum(obs_mask&~global_mask)),
                                   **{f"radius{r}_specific_common_points":int(derived["radius_specific_common"][r].sum()) for r in RADII}))
        mask_path=mask_root/(key.replace("/","__")+".npz")
        np.savez_compressed(mask_path,global_mask=global_mask,observation_only_mask=obs_mask,
                            radius_specific_common=np.stack([derived["radius_specific_common"][r] for r in RADII]),
                            source_point_index=packet["corner_index"] if kind=="checker" else np.arange(len(z)),
                            source_depth_mm=z,key=packet["key"],set_type=packet["set_type"])
        for vi,name in enumerate(derived["names"]):
            for state in STATES:
                current=derived["states"][(vi,state)]
                for radius,views in derived["selected"].items():
                    eligible=derived["observed_eligible"][radius][vi]&derived["valid_z"]
                    pred=current["predictions"][radius]
                    own_positive=eligible&np.isfinite(pred)&(pred>0)
                    if np.any(global_mask&~own_positive):
                        raise AssertionError("Global mask contains an invalid variant/state/radius point")
                    delta=pred[global_mask]-z[global_mask]
                    residual=current["corrected"][views][:,global_mask] \
                        -(current["A"]/z[global_mask]+current["C"])[None,:,None]*uv[views,None]
                    metrics=reference_free_metrics(current,uv,views,global_mask)
                    rows.append(dict(dataset=dataset,key=key,set_type=kind,fold=fold,variant=name,state=state,radius=radius,
                        n_requested=len(z),n_common=int(global_mask.sum()),
                        mae_mm=mean_or_none(abs(delta)),bias_mm=mean_or_none(delta),
                        reference_forward_component_rms_px=float(np.sqrt(np.mean(residual**2))) if global_mask.any() else None,
                        **metrics))
                    coverage.append(dict(dataset=dataset,key=key,set_type=kind,variant=name,state=state,radius=radius,
                        requested_points=len(z),own_observation_and_reference_eligible=int(eligible.sum()),
                        own_positive_inverse_points=int(own_positive.sum()),own_invalid_inverse=int(np.sum(eligible&~own_positive)),
                        radius_specific_all_variant_state_common=int(derived["radius_specific_common"][radius].sum()),
                        global_all_radius_variant_state_common=int(global_mask.sum()),
                        additional_support_loss_to_global_mask=int(np.sum(derived["radius_specific_common"][radius]&~global_mask))))
                    free=reference_free_metrics(current,uv,views,obs_mask)
                    reference_free.append(dict(dataset=dataset,key=key,set_type=kind,fold=fold,variant=name,state=state,radius=radius,
                                               n_requested=len(z),n_common=int(obs_mask.sum()),**free))
    return rows,coverage,reference_free,frame_coverage,summary


def aggregate(rows,metrics):
    groups=defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in ["dataset","set_type","variant","state","radius"])].append(row)
    result=[]
    for key,group in groups.items():
        item=dict(zip(["dataset","set_type","variant","state","radius"],key))
        item.update(requested_frames=len(group),scored_frames=sum(r["n_common"]>0 for r in group),
                    requested_points=sum(r["n_requested"] for r in group),common_points=sum(r["n_common"] for r in group),
                    zero_common_frame_keys=[r["key"] for r in group if not r["n_common"]])
        for metric in metrics:
            v=[r[metric] for r in group if r[metric] is not None]
            item[metric]=float(np.mean(v)) if v else None
        result.append(item)
    return result


def paired_effects(rows,metrics,comparisons=("radius_minus_radius1","radius_minus_radius2","variant_minus_ideal_current")):
    lookup={tuple(r[k] for k in ["dataset","key","variant","state","radius"]):r for r in rows}
    groups=defaultdict(list)
    for row in rows:
        for comparison in comparisons:
            if comparison.startswith("radius_minus_radius"):
                base_radius=int(comparison.removeprefix("radius_minus_radius"))
                if row["radius"]==base_radius:continue
                baseline=(row["dataset"],row["key"],row["variant"],row["state"],base_radius)
            else:
                if row["variant"]=="ideal__current":continue
                baseline=(row["dataset"],row["key"],"ideal__current",row["state"],row["radius"])
            base=lookup[baseline]
            if row["n_common"]!=base["n_common"]:
                raise AssertionError("Paired angular or variant comparison changed support")
            for metric in metrics:
                key=tuple(row[k] for k in ["dataset","set_type","variant","state","radius"])+(comparison,metric)
                d=None if row[metric] is None or base[metric] is None else row[metric]-base[metric]
                groups[key].append((row["key"],d))
    results=[]
    for key,values in groups.items():
        item=dict(zip(["dataset","set_type","variant","state","radius","comparison","metric"],key))
        d=np.array([v for _,v in values if v is not None])
        item.update(requested_frames=len(values),paired_frames=len(d),mean_difference=mean_or_none(d),
                    median_difference=float(np.median(d)) if len(d) else None,
                    wins=int(np.sum(d<0)),ties=int(np.sum(d==0)),
                    nominal_frame_wilcoxon_p=float(wilcoxon(d).pvalue) if len(d) and np.any(d) else (1. if len(d) else None),
                    excluded_zero_common_frames=[k for k,v in values if v is None])
        results.append(item)
    return results


def draw(out,summary,within=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    datasets=sorted({r["dataset"] for r in summary})
    fig,axes=plt.subplots(len(datasets),2,figsize=(11,2.8*len(datasets)),squeeze=False)
    for i,dataset in enumerate(datasets):
        for j,kind in enumerate(["checker","real"]):
            for variant in ["ideal__none","ideal__current","ideal__full","local__current","smooth__current"]:
                rows=sorted([r for r in summary if r["dataset"]==dataset and r["set_type"]==kind
                             and r["state"]=="field" and r["variant"]==variant],key=lambda r:r["radius"])
                if rows:
                    base=next((r["mae_mm"] for r in rows if r["radius"]==2),None)
                    values=[r["mae_mm"]/base if within and base and r["mae_mm"] is not None else r["mae_mm"] for r in rows]
                    axes[i,j].plot([r["radius"] for r in rows],values,"o-",label=variant)
            title=dataset+" "+kind+" | "+("each variant's fixed points" if within else "all-variant fixed points")
            if not within:
                support=next((r for r in summary if r["dataset"]==dataset and r["set_type"]==kind
                              and r["variant"]=="ideal__current" and r["state"]=="field" and r["radius"]==2),None)
                if support:
                    title+="\npoints "+str(support["common_points"])+"/"+str(support["requested_points"])
            axes[i,j].set_title(title)
            axes[i,j].set_xlabel("maximum cardinal angular step")
            axes[i,j].set_ylabel("MAE / same-variant r2 MAE" if within else "frame-equal MAE [mm]")
            axes[i,j].set_xticks(RADII);axes[i,j].legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/"angular_common_depth.png",dpi=160);plt.close(fig)


def synthetic_checks(out):
    p=4;uv=scene.UV[:,::-1]
    names=scene.NAMES;center=np.array([[60,60],[90,80],[120,110],[140,130]],float)
    ds=np.array([2.,2.,.5,2.])
    side=center[None]+ds[None,:,None]*uv[:,None]
    packet=dict(variants=np.array(names),set_type=np.array("checker"),corner_depth_mm=1000/(ds+.5),
                corner_xy=np.broadcast_to(side,(len(names),)+side.shape).copy(),
                corner_valid=np.ones((len(names),17,p),bool),image_shape_hw=np.array([240,320]),uv_vu=scene.UV)
    fits={}
    for name in names:
        for state in STATES:
            prefix=name+"__fold0__"+state
            fits[prefix+"__A"]=np.array(1000.)
            fits[prefix+"__C"]=np.array(-.5)
            fits[prefix+"__field"]=np.zeros((16,2,3,4))
    perfect=prepare_frame(packet,fits,0)
    assert perfect["inverse_common"].all() and perfect["observation_common"].all()
    m=reference_free_metrics(perfect["states"][(0,"curve")],perfect["uv"],perfect["selected"][4],perfect["inverse_common"])
    assert all(v==0 for v in m.values())
    packet["corner_valid"][0,0,1]=False
    fits[names[1]+"__fold0__curve__C"]=np.array(1.)
    # The +4 horizontal view gets a known perpendicular shift at source point3.
    horizontal=int(np.flatnonzero(np.all(scene.UV==[0,4],axis=1))[0])
    packet["corner_xy"][:,horizontal,3,1]+=.2
    derived=prepare_frame(packet,fits,0)
    assert np.array_equal(derived["inverse_common"],[True,False,False,True])
    assert np.array_equal(derived["observation_common"],[True,False,True,True])
    assert np.array_equal(derived["variant_inverse_common"][0],[True,False,True,True])
    assert np.array_equal(derived["variant_inverse_common"][1],[True,True,False,True])
    assert np.array_equal(derived["variant_inverse_common"][2],[True,True,True,True])
    assert derived["radius_specific_common"][1].sum()==3 and derived["radius_specific_common"][4].sum()==2
    current=derived["states"][(0,"curve")]
    r1=reference_free_metrics(current,derived["uv"],derived["selected"][1],derived["inverse_common"])
    r4=reference_free_metrics(current,derived["uv"],derived["selected"][4],derived["inverse_common"])
    expected_transverse=.2/np.sqrt(16*2)
    expected_forward=.2/np.sqrt(16*2*2)
    assert r1["transverse_rms_px"]==0
    assert abs(r4["transverse_rms_px"]-expected_transverse)<1e-12
    assert abs(r4["self_forward_component_rms_px"]-expected_forward)<1e-12
    assert abs(r4["transverse_per_step_rms_px_per_step"]-expected_transverse/4)<1e-12
    assert abs(r4["self_forward_per_step_component_rms_px_per_step"]-expected_forward/4)<1e-12
    assert r4["view_MAD_px_per_step"]==0 and r4["along_dispersion_rms_px_per_step"]==0
    original_mask=derived["observation_common"].copy()
    packet["corner_depth_mm"][0]=np.nan
    altered=prepare_frame(packet,fits,0)
    assert np.array_equal(altered["observation_common"],original_mask)
    assert not altered["inverse_common"][0]
    result=dict(status="passed",perfect_geometry_all_reference_free_metrics_zero=True,
                all_combinations_global_mask=[True,False,False,True],
                observation_only_mask=[True,False,True,True],
                radius_specific_support_counts=[int(derived["radius_specific_common"][r].sum()) for r in RADII],
                known_transverse_perturbation_px=.2,recovered_transverse_rms_px=r4["transverse_rms_px"],
                analytic_transverse_rms_px=expected_transverse,
                recovered_self_forward_component_rms_px=r4["self_forward_component_rms_px"],
                analytic_self_forward_component_rms_px=expected_forward,
                observation_only_mask_independent_of_reference_z=True)
    scene.dump(Path(out)/"synthetic_checks.json",result)
    return result


def within_variant(datasets,out):
    """Each variant has its own frozen support across all radii/both states."""
    out=Path(out)/"within_variant"
    out.mkdir(parents=True,exist_ok=True)
    source_frames=scene.load(ROOT/"sources/manifest.json")["frames"]
    rows=[];free=[];coverage=[];frame_coverage=[]
    for dataset in datasets:
        folder=ROOT/"scene"/dataset
        fits=load_packet(folder/"fits.npz")
        summary=scene.load(folder/"summary.json")
        original=load_packet(scene.E38/"inputs"/dataset/"corner_packet.npz")
        original_keys=list(original["frame_keys"].astype(str))
        paths=sorted(folder.glob("*/*_observations.npz"))
        expected={f["key"] for f in source_frames if f["dataset"]==dataset and
                  (f["set_type"]=="real" or f["key"] in original_keys)}
        actual={p.parent.name+"/"+p.stem.removesuffix("_observations") for p in paths}
        if actual!=expected:
            raise ValueError("Within-variant extraction roster is incomplete")
        mask_root=out/"masks"/dataset
        mask_root.mkdir(parents=True,exist_ok=True)
        for path in paths:
            packet=load_packet(path)
            if int(packet.get("variant_order_version",0))!=2 or list(packet["variants"].astype(str))!=scene.NAMES:
                raise ValueError("Within-variant study requires actual repaired v2 main12 packets")
            key,kind=str(packet["key"]),str(packet["set_type"])
            fold=frame_fold(dataset,key,kind,original_keys,source_frames)
            d=prepare_frame(packet,fits,fold)
            z,uv=d["z"],d["uv"]
            for vi,name in enumerate(d["names"]):
                mask=d["variant_inverse_common"][vi]
                obs=d["variant_observation_common"][vi]
                if np.any(d["inverse_common"]&~mask):
                    raise AssertionError("Strict global mask is not nested within its variant mask")
                frame_coverage.append(dict(dataset=dataset,key=key,set_type=kind,variant=name,
                    requested_points=len(z),variant_observation_common_all_radii=int(obs.sum()),
                    variant_positive_inverse_common_all_radii=int(mask.sum()),
                    all_variant_positive_inverse_common=int(d["inverse_common"].sum()),
                    extra_points_over_all_variant_common=int(np.sum(mask&~d["inverse_common"])),
                    **{f"radius{r}_variant_specific_common":int(d["variant_radius_specific_common"][r][vi].sum()) for r in RADII}))
                for state in STATES:
                    current=d["states"][(vi,state)]
                    for radius,views in d["selected"].items():
                        pred=current["predictions"][radius]
                        delta=pred[mask]-z[mask]
                        residual=current["corrected"][views][:,mask] \
                            -(current["A"]/z[mask]+current["C"])[None,:,None]*uv[views,None]
                        metrics=reference_free_metrics(current,uv,views,mask)
                        rows.append(dict(dataset=dataset,key=key,set_type=kind,fold=fold,variant=name,state=state,radius=radius,
                            n_requested=len(z),n_common=int(mask.sum()),mae_mm=mean_or_none(abs(delta)),
                            bias_mm=mean_or_none(delta),
                            reference_forward_component_rms_px=float(np.sqrt(np.mean(residual**2))) if mask.any() else None,
                            **metrics))
                        free.append(dict(dataset=dataset,key=key,set_type=kind,fold=fold,variant=name,state=state,radius=radius,
                            n_requested=len(z),n_common=int(obs.sum()),**reference_free_metrics(current,uv,views,obs)))
                        own=d["observed_eligible"][radius][vi]&d["valid_z"]
                        positive=np.isfinite(pred)&(pred>0)
                        if np.any(mask&~(own&positive)):
                            raise AssertionError("Variant common mask has an invalid inverse or observation")
                        coverage.append(dict(dataset=dataset,key=key,set_type=kind,variant=name,state=state,radius=radius,
                            n_requested=len(z),own_observation_reference_eligible=int(own.sum()),
                            own_positive_inverse_points=int(np.sum(own&positive)),
                            radius_specific_common_both_states=int(d["variant_radius_specific_common"][radius][vi].sum()),
                            variant_all_radius_both_state_common=int(mask.sum()),
                            extra_radius_support_loss=int(np.sum(d["variant_radius_specific_common"][radius][vi]&~mask))))
            np.savez_compressed(mask_root/(key.replace("/","__")+".npz"),
                variant_global_mask=d["variant_inverse_common"],variant_observation_only_mask=d["variant_observation_common"],
                radius_variant_common=np.stack([d["variant_radius_specific_common"][r] for r in RADII]),
                variants=packet["variants"],source_point_index=packet["corner_index"] if kind=="checker" else np.arange(len(z)))
        print(json.dumps(dict(dataset=dataset,within_variant_frames=len(paths))),flush=True)
    results=aggregate(rows,METRICS)
    free_metrics=METRICS[3:]
    free_results=aggregate(free,free_metrics)
    paired=paired_effects(rows,METRICS,("radius_minus_radius1","radius_minus_radius2"))
    free_paired=paired_effects(free,free_metrics,("radius_minus_radius1","radius_minus_radius2"))
    for name,values in [("per_frame.csv",rows),("per_frame_observation_only.csv",free),
                        ("coverage.csv",coverage),("frame_coverage.csv",frame_coverage),
                        ("paired.csv",paired),("paired_observation_only.csv",free_paired)]:
        scene.write_csv(out/name,values)
    scene.dump(out/"summary.json",dict(protocol=dict(
        comparison="within each variant only; all radii1..4 and curve/field states share its own fixed source point mask",
        inverse_mask="variant's observations valid for all17pages, SL Z positive/finite, all8 inverse predictions positive finite",
        observation_only_mask="same variant all17pages valid/finite, no Z or inverse filter",
        frozen_fits="exact same saved17-view train-fold A/C/field as strict/main study; no refit or selection by test error",
        units="LF subview pixels, per-angular-step disparity, mm depth; not raw sensor pixels",
        boundary="Different variants may retain different points; do not rank their MAEs from this table as a common-mask comparison",
        statistics="equal frame mean; negative delta denotes smaller value; nominal unadjusted frame paired Wilcoxon"),
        counts=dict(datasets=len(datasets),frames=len(frame_coverage)//12,variant_frame_rows=len(frame_coverage)),
        results=results,paired=paired,observation_only_results=free_results,observation_only_paired=free_paired,
        frame_coverage=frame_coverage))
    draw(out,results,within=True)


def run(datasets,out,combine_all=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    source_frames=scene.load(ROOT/"sources/manifest.json")["frames"]
    rows=[];coverage=[];free=[];frame_coverage=[]
    for dataset in datasets:
        r,c,f,fc,_=evaluate_dataset(dataset,out,source_frames)
        scene.dump(out/"parts"/(dataset+".json"),dict(rows=r,coverage=c,free=f,frame_coverage=fc))
        rows+=r;coverage+=c;free+=f;frame_coverage+=fc
        print(json.dumps(dict(dataset=dataset,frames=len(fc),requested_points=sum(x["requested_points"] for x in fc),
                             global_common_points=sum(x["positive_inverse_common_all_radii_points"] for x in fc))),flush=True)
    if combine_all:
        rows=[];coverage=[];free=[];frame_coverage=[]
        for dataset in DATASETS:
            part=scene.load(out/"parts"/(dataset+".json"))
            rows+=part["rows"];coverage+=part["coverage"];free+=part["free"];frame_coverage+=part["frame_coverage"]
        datasets=DATASETS
    primary=aggregate(rows,METRICS)
    free_metrics=METRICS[3:]
    independent=aggregate(free,free_metrics)
    paired=paired_effects(rows,METRICS)
    paired_free=paired_effects(free,free_metrics)
    scene.write_csv(out/"per_frame.csv",rows);scene.write_csv(out/"coverage.csv",coverage)
    scene.write_csv(out/"frame_coverage.csv",frame_coverage)
    scene.write_csv(out/"per_frame_observation_only.csv",free)
    scene.write_csv(out/"paired.csv",paired);scene.write_csv(out/"paired_observation_only.csv",paired_free)
    scene.dump(out/"summary.json",dict(
        protocol=dict(inputs="actual v2 main12 labels, native17 cardinal views; saved train-fold fit parameters only; no refit",
                      main_mask="one source point identity mask per frame shared by all12 variants x2states x4radii, all observations finite/valid and all inverse predictions positive finite",
                      observation_only_mask="all12variants x17views valid finite; no Z or inverse filtering, same mask for all states/radii",
                      radii="cardinal cross steps1..radius, 4/8/12/16 noncenter views; same trained17-view curve/field for every radius",
                      units="depth mm; forward and transverse LF subview pixels; disparity/MAD LF pixels per angular step; these are not raw sensor pixels",
                      reference_forward="corrected delta-(A/SL_Z+C)*uv; no inverse, still SL-reference dependent",
                      self_forward="corrected delta-mean(observed per-step D)*uv; reference-free calculation, model calibration may have used SL",
                      source_identity="center transport and reference Z/feature IDs inherited unchanged; masks exported per frame",
                      aggregation="equal frame mean, checker/real and batch reported separately; support losses and zero-common frames retained",
                      statistics="nominal frame-paired Wilcoxon, exploratory unadjusted; negative delta denotes smaller metric"),
        counts=dict(datasets=len(datasets),frames=len(frame_coverage),requested_points=sum(r["requested_points"] for r in frame_coverage),
                    global_common_points=sum(r["positive_inverse_common_all_radii_points"] for r in frame_coverage)),
        results=primary,paired=paired,observation_only_results=independent,observation_only_paired=paired_free,
        frame_coverage=frame_coverage))
    draw(out,primary)


def validate_derived(out,datasets):
    """Mask closure, actual v2 roster, frozen-fit and same-mask root anchors."""
    out=Path(out)
    primary=scene.load(out/"summary.json")
    within=scene.load(out/"within_variant/summary.json")
    maximum={key:0. for key in ["mae_mm","bias_mm","reference_forward_component_rms_px",
                               "transverse_rms_px","view_MAD_px_per_step"]}
    same_mask_rows=0
    with (out/"per_frame.csv").open(encoding="utf-8-sig",newline="") as f:
        derived=list(csv.DictReader(f))
    root_rows={}
    fit_difference=0.
    for dataset in datasets:
        folder=ROOT/"scene"/dataset
        with (folder/"per_frame.csv").open(encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                root_rows[tuple(row[k] for k in ["dataset","key","variant","state","radius"])]=row
        info=scene.load(folder/"summary.json")
        fits=load_packet(folder/"fits.npz")
        for row in info["fits"]:
            for state in STATES:
                prefix=row["variant"]+"__fold"+str(row["fold"])+"__"+state
                for coefficient in ["A","C"]:
                    fit_difference=max(fit_difference,abs(float(fits[prefix+"__"+coefficient])-row[state+"_"+coefficient]))
    root_mapping=dict(mae_mm="mae_mm",bias_mm="bias_mm",reference_forward_component_rms_px="component_rms_px",
                      transverse_rms_px="transverse_rms_px",view_MAD_px_per_step="view_MAD_px")
    for row in derived:
        key=tuple(row[k] for k in ["dataset","key","variant","state","radius"])
        base=root_rows[key]
        if int(row["n_common"])!=int(base["n_common"]) or int(row["n_common"])==0:
            continue
        # Our exported global mask is a subset of the root radius-specific mask;
        # equal counts therefore identify the identical actual point set.
        same_mask_rows+=1
        for metric,root_metric in root_mapping.items():
            maximum[metric]=max(maximum[metric],abs(float(row[metric])-float(base[root_metric])))
    if not same_mask_rows or max(maximum.values())>1e-8 or fit_difference!=0:
        raise AssertionError(dict(same_mask_rows=same_mask_rows,metric_max_difference=maximum,fit_difference=fit_difference))
    masks_checked=0
    for dataset in datasets:
        main_masks=sorted((out/"masks"/dataset).glob("*.npz"))
        for path in main_masks:
            main=load_packet(path)
            own=load_packet(out/"within_variant/masks"/dataset/path.name)
            mask=main["global_mask"]
            if np.any(mask[None]&~own["variant_global_mask"]) \
                    or np.any(mask&~main["observation_only_mask"]) \
                    or np.any(mask[None]&~main["radius_specific_common"]):
                raise AssertionError("Derived support masks do not have required nesting")
            if np.any(own["variant_global_mask"]&~own["variant_observation_only_mask"]) \
                    or np.any(own["variant_global_mask"][None]&~own["radius_variant_common"]):
                raise AssertionError("Within-variant angular support is not fixed and nested")
            masks_checked+=1
    strict_groups=defaultdict(set)
    own_groups=defaultdict(set)
    for row in derived:
        strict_groups[(row["dataset"],row["key"])].add(int(row["n_common"]))
    with (out/"within_variant/per_frame.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            own_groups[(row["dataset"],row["key"],row["variant"])].add(int(row["n_common"]))
    if any(len(value)!=1 for value in strict_groups.values()) or any(len(value)!=1 for value in own_groups.values()):
        raise AssertionError("A within-comparison row changed its point denominator")
    if masks_checked!=primary["counts"]["frames"] or masks_checked!=within["counts"]["frames"]:
        raise AssertionError("Mask or variant-frame coverage is incomplete")
    coverage_close=True
    with (out/"coverage.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            if int(row["own_positive_inverse_points"])+int(row["own_invalid_inverse"])!=int(row["own_observation_and_reference_eligible"]):
                coverage_close=False
    if not coverage_close:
        raise AssertionError("Inverse support denominator does not close")
    result=dict(status="passed",actual_source_frames=masks_checked,
                strict_fixed_support_frame_groups=len(strict_groups),
                within_variant_fixed_support_frame_groups=len(own_groups),
                all_masks_nested_and_same_source_identity=True,inverse_coverage_denominators_close=True,
                root_same_point_mask_rows_compared=same_mask_rows,root_same_point_metric_max_difference=maximum,
                saved_fit_vs_root_summary_coefficient_max_difference=fit_difference,
                no_training_refit=True)
    scene.dump(out/"validation.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets",nargs="+",default=DATASETS)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--audit-replay",action="store_true")
    parser.add_argument("--audit-dataset",default="20260524")
    parser.add_argument("--audit-key",default="checkerboard/00001")
    parser.add_argument("--self-test-only",action="store_true")
    parser.add_argument("--combine-all",action="store_true",help="After requested batches derive, combine all five saved per-batch parts")
    parser.add_argument("--within-variant-only",action="store_true")
    parser.add_argument("--all-studies",action="store_true")
    parser.add_argument("--validate-only",action="store_true")
    args=parser.parse_args()
    if args.audit_replay:
        print(json.dumps(audit_decoder_replay(args.audit_dataset,args.audit_key,args.out),indent=2));return
    if args.validate_only:
        print(json.dumps(validate_derived(args.out,args.datasets),indent=2));return
    checks=synthetic_checks(args.out)
    if args.self_test_only:
        print(json.dumps(checks,indent=2));return
    if args.within_variant_only:
        within_variant(args.datasets,args.out);return
    run(args.datasets,args.out,args.combine_all)
    if args.all_studies:
        within_variant(args.datasets,args.out)
        validate_derived(args.out,args.datasets)


if __name__=="__main__":
    main()
