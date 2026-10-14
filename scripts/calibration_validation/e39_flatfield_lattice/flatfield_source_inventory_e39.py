"""E39 bounded RAW/public source binding and minimal current-frontend replay.

Read E38's real file roster and config-resolved raw assets. The only root
relocation is the archived 20260930 F->H map, never a date/stem-only broad join.
Multi-BMP 1031 folders are spatial scan acquisitions; noscan3 selects one BMP
by the production mtime rule. Source selection and remaining ambiguity are
explicit. Source/public/raw/calibration files are never written.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT

import argparse
import csv
import gc
import hashlib
import json
import struct
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import tifffile

REPO=Path(__file__).resolve().parents[3]
from configs.contracts import load_config,raw_asset_paths

OUT=RUNS_ROOT / 'calibration/20261010_flatfield_lattice_e39/sources'
E38=RUNS_ROOT / 'calibration/20261009_natural_texture_e38/inputs/manifest.json'
RELOCATION=REPO/"docs/calibration/audits/20260925/hdrive_inventory/f_to_h_candidates.csv"


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def write_csv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def bmp_header(path):
    path=Path(path)
    with path.open("rb") as stream:header=stream.read(54)
    if len(header)<54 or header[:2]!=b"BM":raise ValueError("Invalid BMP header")
    declared=struct.unpack_from("<I",header,2)[0]
    offset=struct.unpack_from("<I",header,10)[0]
    width,height=struct.unpack_from("<ii",header,18)
    bpp=struct.unpack_from("<H",header,28)[0]
    compression=struct.unpack_from("<I",header,30)[0]
    expected=offset+((abs(width)*bpp+31)//32*4)*abs(height)
    actual=path.stat().st_size
    return dict(shape_hw=[abs(height),abs(width)],bits_per_pixel=bpp,compression=compression,
        declared_bytes=declared,actual_bytes=actual,expected_uncompressed_bytes=expected,
        uncompressed_length_complete=(compression==0 and expected==actual),
        source_encoding="BMP8 indexed grayscale candidate; actual decode checked in replay" if bpp==8 else "needs decode")


def file_record(path):
    path=Path(path);s=path.stat()
    return dict(path=str(path),name=path.name,bytes=s.st_size,mtime_ns=s.st_mtime_ns)


def config_summary(config):
    pp=config["preprocess"];extract=config["extract_options"]
    return dict(dataset=config["dataset_name"],output_root=str(config["paths"]["output_root"]),
        preprocess={k:pp[k] for k in ["Nnum","crop_h","crop_w","flip_h","flip_w","input_postfix",
            "output_scale","output_dtype","white_percentile","white_relative_floor","white_view_spec",
            "enable_highlight_processing","nan_fill_iterations","min_valid_weight"]},
        extract_options={k:extract[k] for k in ["enable_white_balance","enable_bad_pixel_mask"]},
        raw_assets={k:dict(path=str(p),exists=p.exists(),bytes=p.stat().st_size if p.exists() else None)
                    for k,p in raw_asset_paths(config).items() if k!="asset_dir"},
        source_policy="NoScan.process: stable sort directory BMPs by st_mtime, then first; no spatial scan fusion",
        view_policy="Stored81 pages row-major9x9; compare selected explicit nine pages only")


def inventory(out=OUT):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    old=json.loads(E38.read_text(encoding="utf-8"))
    with RELOCATION.open(encoding="utf-8-sig",newline="") as stream:
        moves={(r["dataset"],r["set"],r["stem"]):r for r in csv.DictReader(stream)}
    configs={d:load_config("dataset_"+d) for d in sorted({f["dataset"] for f in old["frames"]})}
    records=[]
    for frame in old["frames"]:
        ds,group=frame["dataset"],frame["group"];stem=frame["key"].rsplit("/",1)[-1]
        config=configs[ds]
        entry=next(e for e in config["paths"]["checkerboard_sets"]+config["paths"]["real_sets"] if e["name"]==group)
        configured=entry["input_root"]/stem;source=configured;move=None
        if not source.is_dir() and (ds,group,stem) in moves:
            move=moves[(ds,group,stem)];source=Path(move["h_candidate"])
            if str(configured).lower()!=move["configured_raw"].lower():
                raise ValueError("Archived relocation not bound to configured source identity")
        exists=source.is_dir()
        postfix=config["preprocess"]["input_postfix"].lower()
        candidates=sorted([p for p in source.iterdir() if p.is_file() and p.suffix.lower()==postfix],
                          key=lambda p:p.stat().st_mtime) if exists else []
        chosen=candidates[0] if candidates else None
        tied=[p for p in candidates if p.stat().st_mtime==chosen.stat().st_mtime] if chosen else []
        original=Path(frame["views_path"])
        with tifffile.TiffFile(original) as tif:
            public_header=dict(pages=len(tif.pages),shape_hw=list(tif.pages[0].shape),dtype=str(tif.pages[0].dtype))
        record=dict(dataset=ds,group=group,set_type=frame["set_type"],key=frame["key"],stem=stem,
            configured_source_folder=str(configured),source_folder=str(source),
            relocation_evidence=str(RELOCATION) if move else None,
            public_views_path=str(original),depth_path=frame["depth_path"],public_header=public_header,
            shape_hw=frame["shape_hw"],intensity_scale=frame["intensity_scale"],
            chosen_raw_pages_zero=frame["chosen_raw_pages_zero"],uv_offsets_vu=frame["uv_offsets_vu"],
            center_page_zero=frame["center_page_zero"],source_folder_exists=exists,
            raw_candidate_count=len(candidates),raw_candidates=[file_record(p) for p in candidates],
            source_raw_path=str(chosen) if chosen else None,
            selected_raw_header=bmp_header(chosen) if chosen and chosen.suffix.lower()==".bmp" else None,
            earliest_mtime_tie_count=len(tied),earliest_mtime_tie_paths=[str(p) for p in tied],
            selection_rule="production stable-mtime-first (directory order preserved on ties)",
            mpdat_paths=[str(p) for p in source.glob("*.mpdat")] if exists else [],
            archived_E38_input_defects=frame.get("input_defects",[]),
            source_binding_status="source_file_roster_bound_pending_pixel_replay" if chosen else "missing_source",
            boundary="Same archived relative source directory/key; no different acquisition or scan fusion substituted. Pixel replay status recorded separately.")
        records.append(record)
    groups=[]
    for ds,group in sorted({(r["dataset"],r["group"]) for r in records}):
        subset=[r for r in records if (r["dataset"],r["group"])==(ds,group)]
        groups.append(dict(dataset=ds,group=group,files=len(subset),source_files_resolved=sum(r["source_raw_path"] is not None for r in subset),
            relocated_files=sum(r["relocation_evidence"] is not None for r in subset),
            raw_count_histogram=dict(Counter(str(r["raw_candidate_count"]) for r in subset)),
            raw_shapes=sorted({tuple(r["selected_raw_header"]["shape_hw"]) for r in subset if r["selected_raw_header"]}),
            earliest_mtime_tied_files=sum(r["earliest_mtime_tie_count"]>1 for r in subset),
            selected_raw_headers_complete=all(r["selected_raw_header"] and r["selected_raw_header"]["uncompressed_length_complete"] for r in subset)))
    manifest=dict(schema="E39_raw_public_sources_v1",parent_manifest=str(E38),relocation_source=str(RELOCATION),
        operation="bounded configuration/archived relocation lookup; headers only here; source files read-only",
        frames=records,groups=groups,configs=[config_summary(c) for c in configs.values()],
        independent_observations="Files are processing-source identities; exact/raw scan duplicates or physical pose independence not inferred from directory count",
        previous_source_identity_evidence=str(REPO/"docs/calibration/audits/20260925/hdrive_evidence/source_identity_checks.json"))
    write_json(out/"manifest.json",manifest);write_csv(out/"source_mapping.csv",records);write_csv(out/"group_coverage.csv",groups)
    print(json.dumps(dict(files=len(records),resolved=sum(r["source_raw_path"] is not None for r in records),groups=groups),indent=2))
    return manifest


def processor(config,pages):
    """Use original81 white percentile, then subset independent view operations.

    White normalization percentile is over all81 pages, so constructing a nine-
    page preprocessor directly would silently change its calibration scale.
    With highlights disabled (verified), subsequent operations are per-view.
    """
    from pipelines.run_extract_prefield import build_preprocessor
    pp=build_preprocessor(config,"all",raw_asset_paths(config))
    if pp.enable_highlight_processing:
        raise ValueError("Sparse selected-view replay cannot certify all-view highlight matching")
    for name in ["maps_x","maps_y","white_views","bad_mask_views","overexposed_view_mask","white_view_mask","dvs","dus"]:
        value=getattr(pp,name);setattr(pp,name,value[np.asarray(pages)].copy())
    pp.viewidxs=list(pages);pp.N_views=len(pages);pp.center_stack_idx=pages.index(40)
    gc.collect()
    return pp


def comparison(replay,saved):
    diff=np.asarray(replay,float)-np.asarray(saved,float)
    absolute=np.abs(diff)
    return dict(pixels=int(diff.size),max_abs_stored_value=float(absolute.max()),mean_abs_stored_value=float(absolute.mean()),
        abs_p50_p95_p99=list(map(float,np.percentile(absolute,[50,95,99]))),
        exact_fraction=float(np.mean(diff==0)),within1_fraction=float(np.mean(absolute<=1)),
        correlation=float(np.corrcoef(np.asarray(replay).ravel(),np.asarray(saved).ravel())[0,1]))


def replay(out=OUT,dataset=None,representatives=1):
    from pipelines.run_extract_prefield import format_view_output
    out=Path(out);manifest=json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    datasets=[dataset] if dataset else sorted({r["dataset"] for r in manifest["frames"]})
    rows=[];frames=[]
    existing=out/"replay_results.json"
    if existing.exists():
        old=json.loads(existing.read_text(encoding="utf-8"));rows=old["view_rows"];frames=old["frames"]
    for ds in datasets:
        config=load_config("dataset_"+ds);pages=[22,31,38,39,40,41,42,49,58]
        preprocessor=processor(config,pages)
        for group in sorted({r["group"] for r in manifest["frames"] if r["dataset"]==ds}):
            members=sorted([r for r in manifest["frames"] if (r["dataset"],r["group"])==(ds,group)],key=lambda r:int(r["stem"]))
            selected=np.unique(np.linspace(0,len(members)-1,min(representatives,len(members))).astype(int))
            for idx in selected:
                record=members[int(idx)]
                if any(r["dataset"]==ds and r["key"]==record["key"] for r in frames):continue
                raw=cv2.imread(record["source_raw_path"],cv2.IMREAD_GRAYSCALE)
                if raw is None:raise ValueError("Source BMP failed real decode")
                predicted=format_view_output(preprocessor.process(raw),config["preprocess"]["output_dtype"])
                with tifffile.TiffFile(record["public_views_path"]) as tif:
                    saved=np.stack([tif.pages[p].asarray() for p in pages])
                if predicted.shape!=saved.shape or predicted.dtype!=saved.dtype:
                    raise ValueError(f"Replay domain/encoding differs: {ds} {record['key']} {predicted.shape}/{predicted.dtype} {saved.shape}/{saved.dtype}")
                frame_record=dict(dataset=ds,group=group,key=record["key"],source_raw_path=record["source_raw_path"],
                    public_views_path=record["public_views_path"],selected_pages_zero=pages,
                    raw_shape=list(raw.shape),raw_dtype=str(raw.dtype),raw_decoded_pixels_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
                    public_dtype=str(saved.dtype),overall=comparison(predicted,saved),
                    protocol="Current canonical81-view White percentile; selected9 per-view processing, full current bad-mask+NaN-fill+configured encoding; highlights verified off",
                    brightness_fit_used=False,geometric_fit_used=False)
                rows.extend([dict(dataset=ds,group=group,key=record["key"],source_raw_path=record["source_raw_path"],page_zero=page,
                    **comparison(predicted[i],saved[i])) for i,page in enumerate(pages)])
                frames.append(frame_record)
                np.savez_compressed(out/f"{ds}_{group}_{record['stem']}_replay_sparse.npz",
                    public=saved[:,::16,::16],replayed=predicted[:,::16,::16],pages=np.array(pages))
                print(f"replayed {ds} {record['key']}: {frame_record['overall']}",flush=True)
                write_json(existing,dict(frames=frames,view_rows=rows,boundary="Representative pixels/images, not all468 pixel-exact certification"))
                write_csv(out/"replay_view_results.csv",rows)
        del preprocessor;gc.collect()
    return frames


def identity1031(out=OUT):
    from pipelines.run_extract_prefield import format_view_output
    out=Path(out);manifest=json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    preprocessor=processor(load_config("dataset_20251031"),[40])
    rows=[]
    for i,record in enumerate(r for r in manifest["frames"] if r["dataset"]=="20251031"):
        raw=cv2.imread(record["source_raw_path"],cv2.IMREAD_GRAYSCALE)
        predicted=format_view_output(preprocessor.process(raw),"uint8")[0]
        with tifffile.TiffFile(record["public_views_path"]) as tif:saved=tif.pages[40].asarray()
        rows.append(dict(dataset=record["dataset"],group=record["group"],key=record["key"],
            source_raw_path=record["source_raw_path"],earliest_mtime_tie_count=record["earliest_mtime_tie_count"],
            **comparison(predicted,saved)))
        if (i+1)%20==0:print(f"1031 center identity {i+1}/120",flush=True)
    summary=dict(frames=len(rows),total_pixels=sum(r["pixels"] for r in rows),
        pixel_exact_frames=sum(r["max_abs_stored_value"]==0 for r in rows),
        mtime_tied_frames=sum(r["earliest_mtime_tie_count"]>1 for r in rows),
        max_abs_stored_uint8_value=max(r["max_abs_stored_value"] for r in rows),
        median_frame_mean_abs_stored_uint8_value=float(np.median([r["mean_abs_stored_value"] for r in rows])),
        failed_keys=[r["key"] for r in rows if r["max_abs_stored_value"]>0],
        protocol="All120 configured-H relocated folders; exact recorded mtime-first RAW; complete production badfill/clip and81-view White normalization; centerpage40 only; no brightness/geometric fit",
        boundary="Every selected RAW is verified against its own public center image. Does not certify all81 views, originalF bytes or equivalence of9 spatial-scan frames.")
    write_json(out/"1031_all_center_identity.json",dict(summary=summary,rows=rows))
    write_csv(out/"1031_all_center_identity.csv",rows)
    print(json.dumps(summary,indent=2));return summary


def version_probe0524(out=OUT):
    from pipelines.run_extract_prefield import format_view_output
    out=Path(out);manifest=json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    config=load_config("dataset_20260524");pages=[22,31,38,39,40,41,42,49,58]
    preprocessor=processor(config,pages);rows=[]
    for group in ["checkerboard","checkerboard2","real1"]:
        record=min((r for r in manifest["frames"] if (r["dataset"],r["group"])==("20260524",group)),key=lambda r:int(r["stem"]))
        raw=cv2.imread(record["source_raw_path"],cv2.IMREAD_GRAYSCALE)
        with tifffile.TiffFile(record["public_views_path"]) as tif:saved=np.stack([tif.pages[p].asarray() for p in pages])
        for scale in [350.,320.]:
            preprocessor.output_scale=scale
            predicted=format_view_output(preprocessor.process(raw),config["preprocess"]["output_dtype"])
            rows.append(dict(dataset="20260524",group=group,key=record["key"],
                source_raw_path=record["source_raw_path"],output_scale=scale,
                brightness_fit_used=False,geometric_fit_used=False,**comparison(predicted,saved)))
    result=dict(candidate_origin="350 is current normalized-config default for0524;320 is explicit saved configuration of the other four large-sensor datasets, tested as a fixed version hypothesis, not fitted to image error",
        rows=rows,boundary="Only three first-file9-view comparisons. A matching candidate numerical encoding does not recover unrecorded full historical pipeline configuration or imply hardware change.")
    write_json(out/"0524_encoding_version_probe.json",result);write_csv(out/"0524_encoding_version_probe.csv",rows)
    print(json.dumps(result,indent=2));return result


def finalize(out=OUT):
    out=Path(out);manifest=json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    replayed=json.loads((out/"replay_results.json").read_text(encoding="utf-8"))
    identity=json.loads((out/"1031_all_center_identity.json").read_text(encoding="utf-8"))
    probe=json.loads((out/"0524_encoding_version_probe.json").read_text(encoding="utf-8"))
    for row in replayed["frames"]:
        if "raw_sha256" in row:row["raw_decoded_pixels_sha256"]=row.pop("raw_sha256")
    write_json(out/"replay_results.json",replayed)
    centerkeys={r["key"] for r in identity["rows"] if r["max_abs_stored_value"]==0}
    exemplars={(r["dataset"],r["key"]):r for r in replayed["frames"]}
    for frame in manifest["frames"]:
        state="unique_configured_RAW_header_bound_no_per_file_pixel_replay"
        if frame["dataset"]=="20251031" and frame["key"] in centerkeys:state="recorded_RAW_full_center_pixel_verified"
        exemplar=exemplars.get((frame["dataset"],frame["key"]))
        if exemplar:frame["representative_nine_view_current_replay"]=exemplar["overall"]
        frame["source_binding_status"]=state
        if frame["dataset"]=="20260524":
            frame["observed_set_encoding_candidate"]=320 if frame["group"].startswith("checkerboard") else 350
            frame["observed_set_encoding_scope"]="First-file9-view exact fixed-candidate check only; no per-file historical config guarantee"
    write_json(out/"manifest.json",manifest);write_csv(out/"source_mapping.csv",manifest["frames"])
    summary=dict(status="complete",source_manifest=str(out/"manifest.json"),source_files=len(manifest["frames"]),
        source_files_resolved=sum(f["source_raw_path"] is not None for f in manifest["frames"]),
        groups=len(manifest["groups"]),source_headers_all_complete=all(g["selected_raw_headers_complete"] for g in manifest["groups"]),
        raw_shapes_by_dataset={ds:sorted({tuple(f["selected_raw_header"]["shape_hw"]) for f in manifest["frames"] if f["dataset"]==ds}) for ds in sorted({f["dataset"] for f in manifest["frames"]})},
        selected_raw_encoding="8-bit uncompressed BMP, cv2.IMREAD_GRAYSCALE uint8 on all replayed inputs",
        source1031_identity=identity["summary"],representative_nine_view_files=len(replayed["frames"]),
        representative_current_pixel_exact_files=sum(r["overall"]["max_abs_stored_value"]==0 for r in replayed["frames"]),
        representative_version_drift=[{k:r[k] for k in ["dataset","group","key","overall"]} for r in replayed["frames"] if r["overall"]["max_abs_stored_value"]>0],
        encoding_probe=probe,source_production_writes=False,
        baseline_notes=["Keep81-view pooled white p99.95 before selecting9/17cardinal pages",
            "Current circle3.5 white scope37/81 excludes cardinal+/-4; additional white scope is a new candidate",
            "All5configs have highlight processing off; full production bad-mask/NaN fill/clipping used for replay",
            "0524 current default350 matches sampled real; archived sampled checker320 differs; do not conflate preprocessing version with hardware change"],
        limits=["Representative9-view parity is not468-file81-view parity",
            "120 selected1031 RAWs are center-verified; originalF unavailable and nine scan members are not equivalent",
            "File identities/header/pixel reproducibility are not K/T/depth physical accuracy or independent-pose certification"])
    write_json(out/"source_summary.json",summary)
    print(json.dumps({k:summary[k] for k in ["status","source_files","source_files_resolved","groups","representative_nine_view_files","representative_current_pixel_exact_files"]},indent=2))
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=["inventory","replay","identity1031","version0524","finalize"],default="inventory")
    parser.add_argument("--dataset");parser.add_argument("--representatives",type=int,default=1)
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args();cv2.setNumThreads(4)
    if args.phase=="inventory":inventory(args.out)
    elif args.phase=="identity1031":identity1031(args.out)
    elif args.phase=="version0524":version_probe0524(args.out)
    elif args.phase=="finalize":finalize(args.out)
    else:replay(args.out,args.dataset,args.representatives)


if __name__=="__main__":main()
