"""Bind natural/chessboard images to a frozen production SL reference chain.

Only derived manifests, previews and small numeric corner packets are written.
No TIFF, calibration MAT, model, device, or remote asset is modified.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT, SCRATCH_ROOT, resolve_runtime_path

import argparse
import json
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import cv2
import tifffile
from PIL import Image, ImageDraw
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[3]
from configs.contracts import load_config, resolve_set_view_spec, resolve_viewidxs

OUT = RUNS_ROOT / 'calibration/20261009_natural_texture_e38/inputs'
OBS = RUNS_ROOT / 'calibration/20260930_all_sl/camera_observations.json'
IDENTITY = RUNS_ROOT / 'calibration/20261009_historical_field_asset_identity'
DATASETS = ("20251031", "20251222", "20260524", "20260526", "20260526_2")
UV9 = np.array([[-2, 0], [-1, 0], [0, -2], [0, -1], [0, 0],
                [0, 1], [0, 2], [1, 0], [2, 0]], dtype=np.int32)
PAGES9 = np.array([22, 31, 38, 39, 40, 41, 42, 49, 58], dtype=np.int32)
LABELS = dict(zip(DATASETS, ("1031", "1222", "0524", "0526", "0526_2")))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")
    temporary.replace(path)


def normalize_path(value):
    return str(value).replace("\\", "/").lower()


def text_cells(array):
    return [str(np.asarray(x).reshape(-1)[0]) for x in np.asarray(array, dtype=object).reshape(-1)]


def header(path):
    with tifffile.TiffFile(path) as tf:
        return dict(pages=len(tf.pages), shape_hw=list(tf.pages[0].shape),
                    dtype=str(tf.pages[0].dtype))


def utc_time(path):
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()


def number_paths(folder):
    return sorted(p for p in folder.glob("*.tif") if re.fullmatch(r"\d+\.tif", p.name))


def read_page(path, page):
    with tifffile.TiffFile(path) as tf:
        return tf.pages[int(page)].asarray()


def image_target_coordinate_anchor(bindings, field, selected):
    """Compare actual target coordinates to the reflected sign on images."""
    correct, reflected, sources = [], [], []
    yy,xx=np.meshgrid(np.arange(-5,6),np.arange(-5,6),indexing="ij")
    def patches(image,xy):
        mx=(xy[:,0,None]+xx.ravel()).astype(np.float32)
        my=(xy[:,1,None]+yy.ravel()).astype(np.float32)
        p=cv2.remap(image.astype(np.float32),mx,my,cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101).astype(float)
        p-=p.mean(axis=1,keepdims=True)
        return p/np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-12)
    for i in np.unique(np.linspace(0,len(bindings)-1,min(3,len(bindings))).astype(int)):
        binding=bindings[int(i)]
        ids=np.arange(binding["row_start_0based"],binding["row_stop_exclusive"])
        positions=field["impts2d_valid"][ids][:,:,selected].transpose(2,0,1)-1
        take=np.linspace(0,len(ids)-1,min(35,len(ids))).astype(int)
        center=positions[4,take]
        source=Path(binding["source_file"])
        ref=patches(read_page(source,40),center)
        for v,page in enumerate(PAGES9):
            if v==4:continue
            displacement=positions[v,take]-center
            good=np.isfinite(displacement).all(axis=1)&(np.linalg.norm(displacement,axis=1)>=.2)
            if not good.any():continue
            image=read_page(source,int(page))
            a=patches(image,positions[v,take][good])
            b=patches(image,center[good]-displacement[good])
            correct.extend(np.sum(a*ref[good],axis=1).tolist())
            reflected.extend(np.sum(b*ref[good],axis=1).tolist())
        sources.append(dict(key=binding["key"],source_file=str(source),center_page_zero=40))
    a,b=np.asarray(correct),np.asarray(reflected)
    difference=a-b
    return dict(source_files_checked=sources,compared_patches=len(a),
                actual_target_ncc_median=float(np.median(a)), reflected_target_ncc_median=float(np.median(b)),
                actual_wins_gt0p01=int((difference>.01).sum()),reflected_wins_gt0p01=int((difference<-.01).sum()),
                ties_within0p01=int((np.abs(difference)<=.01).sum()),
                boundary="Image-based page/sign evidence; no reference depths or fitted field used")


def select_image_policy(path, image_header, config):
    """Only storage/config determines policy, never reference depth/errors."""
    image = read_page(path, 40 if image_header["pages"] == 81 else 4)
    if np.issubdtype(image.dtype, np.integer):
        scale = 1.0 / np.iinfo(image.dtype).max
        policy = "integer_dtype_max_to_unit_interval"
    elif np.nanmax(image) <= 1.5:
        scale, policy = 1.0, "float_already_unit_interval"
    else:
        raise ValueError(f"Float intensity/config not unit-compatible; no silent normalization: {path}")
    return dict(intensity_scale=scale, intensity_policy=policy,
                center_intensity_min_max=[float(np.nanmin(image)), float(np.nanmax(image))],
                configured_output_dtype=config["preprocess"]["output_dtype"],
                configured_pre_uint8_output_scale=float(config["preprocess"]["output_scale"]),
                encoding_source=str(REPO/"pipelines/run_extract_prefield.py")+"::format_view_output",
                boundary="Configured output_scale is the sensor-to-prefield gain, not the divisor for an already encoded uint8 TIFF")


def make_preview(frames, path):
    selection = np.unique(np.linspace(0, len(frames)-1, min(3, len(frames))).astype(int))
    canvas = Image.new("RGB", (600*len(selection), 480), "white")
    draw = ImageDraw.Draw(canvas)
    chosen = []
    for column, index in enumerate(selection):
        frame = frames[int(index)]
        array = read_page(Path(frame["views_path"]), frame["center_page_zero"])
        array = np.clip(np.nan_to_num(array)*frame["intensity_scale"]*255, 0, 255).astype(np.uint8)
        image = Image.fromarray(array).convert("RGB")
        image.thumbnail((594, 444))
        canvas.paste(image, (column*600, 30))
        draw.text((column*600+3, 4), frame["dataset"]+" "+frame["key"], fill="black")
        chosen.append(frame["key"])
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return dict(path=str(path), selected_keys=chosen,
                selection="first/middle/last roster images, not selected by depth or model error",
                image_domain="actual prefield center page; native storage normalization only")


def refresh_projection(date, config, group, stem, image_path, shape_hw, pose_path, archived_depth, out):
    """Use the canonical file-only native reader/projector in an isolated root."""
    from algorithms.depth_projection.project_depth import project_depth_file
    from algorithms.preprocess.no_scan_preprocess import process_mpdat

    destination = out/"projection_refresh"/date/group/(stem+"_z_proj.tif")
    metadata_path = destination.with_suffix(".json")
    floor = max(image_path.stat().st_mtime,pose_path.stat().st_mtime)
    if destination.exists() and metadata_path.exists() and destination.stat().st_mtime>=floor:
        return destination,json.loads(metadata_path.read_text(encoding="utf8"))
    cache = config["depth_cache"]["root"]/group
    xyz_paths = [cache/(stem+"_"+axis+".tif") for axis in ("x","y","z")]
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary_destination = destination.with_name(destination.stem+".partial.tif")
    if group in config["depth_cache"]["sets"] and all(p.exists() for p in xyz_paths):
        source = dict(kind="configured_native_depth_cache",paths=[str(p) for p in xyz_paths])
        project_depth_file(*xyz_paths,pose_path,shape_hw[1],shape_hw[0],temporary_destination)
    else:
        entries=config["paths"]["checkerboard_sets"]+config["paths"]["real_sets"]
        entry=next(e for e in entries if e["name"]==group)
        folder=entry["input_root"]/stem
        raw_files=sorted(folder.glob("*.mpdat"))
        if len(raw_files)!=1:
            raise ValueError(f"Native MPDAT source must be unique, not guessed: {folder}, n={len(raw_files)}")
        source=dict(kind="native_MPDat_via_production_process_mpdat",path=str(raw_files[0]),
                    source_mtime_utc=utc_time(raw_files[0]))
        _,z,x,y=process_mpdat(raw_files[0])
        scratch=out/"projection_refresh"/"temporary_xyz"
        scratch.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=date+"_"+group+"_"+stem+"_",dir=scratch) as temporary:
            xyz_paths=[Path(temporary)/(axis+".tif") for axis in ("x","y","z")]
            for path,array in zip(xyz_paths,(x,y,z)):
                tifffile.imwrite(path,array)
            project_depth_file(*xyz_paths,pose_path,shape_hw[1],shape_hw[0],temporary_destination)
    temporary_destination.replace(destination)
    regenerated=tifffile.imread(destination)
    valid=np.isfinite(regenerated)&(regenerated>0)
    comparison=None
    if archived_depth.exists():
        archived=tifffile.imread(archived_depth)
        if archived.shape==regenerated.shape:
            archived_valid=np.isfinite(archived)&(archived>0)
            common=valid&archived_valid
            difference=np.abs(regenerated[common]-archived[common])
            comparison=dict(common_positive_count=int(common.sum()),
                            positive_support_xor_count=int((valid!=archived_valid).sum()),
                            abs_difference_p50_p95_max_mm=[float(x) for x in np.percentile(difference,[50,95,100])] if common.any() else [])
    metadata=dict(dataset=date,key=group+"/"+stem,output=str(destination),source=source,
                  pose_mat=str(pose_path),pose_mtime_utc=utc_time(pose_path),shape_hw=shape_hw,
                  generated_mtime_utc=utc_time(destination),archived_depth=str(archived_depth),
                  archived_comparison=comparison,
                  source_algorithm=str(REPO/"algorithms/depth_projection/project_depth.py")+"::project_depth_file",
                  boundary="File-only native source loading and projection; archived production unchanged; stored K/T reference")
    write_json(metadata_path,metadata)
    print(json.dumps(dict(refreshed=date+"/"+group+"/"+stem,source=source["kind"],output=str(destination)),ensure_ascii=False),flush=True)
    return destination,metadata


def enumerate_frames(date, config, pose_path, out, refresh_stale=False):
    pose_mtime = pose_path.stat().st_mtime
    records, groups = [], []
    collections = [("checker", x) for x in config["paths"]["checkerboard_sets"]]
    collections += [("real", x) for x in config["paths"]["real_sets"] if x["name"].startswith("real")]
    for set_type, entry in collections:
        group = entry["name"]
        directory = resolve_runtime_path(entry["preprocess_dir"] if set_type == "checker" else entry["output_dir"])
        images = number_paths(directory)
        frame_rows = []
        for image_path in images:
            meta = header(image_path)
            declared_pages = resolve_viewidxs(resolve_set_view_spec(config, group), config["preprocess"]["Nnum"])
            if meta["pages"] != len(declared_pages) or not all(p in declared_pages for p in PAGES9):
                raise ValueError(f"Image angular layout does not bind to the configured cross9: {image_path}")
            selected_pages = [declared_pages.index(int(p)) for p in PAGES9]
            center_page = declared_pages.index(40)
            depth_path = image_path.with_name(image_path.stem+"_z_proj.tif")
            archived_depth=depth_path
            fresh, failures, depth_record = False, [], {}
            if depth_path.exists():
                depth_meta = header(depth_path)
                if depth_meta["shape_hw"] != meta["shape_hw"] or depth_meta["pages"] != 1:
                    failures.append("depth_image_domain_mismatch")
                if depth_path.stat().st_mtime < image_path.stat().st_mtime:
                    failures.append("public_depth_older_than_current_prefield_image")
                if depth_path.stat().st_mtime < pose_mtime:
                    failures.append("public_depth_older_than_current_production_KT")
                original_failures=failures.copy()
                refresh_record=None
                if failures and refresh_stale:
                    depth_path,refresh_record=refresh_projection(date,config,group,image_path.stem,image_path,
                                                                meta["shape_hw"],pose_path,archived_depth,out)
                    depth_meta=header(depth_path)
                    failures=[]
                z = tifffile.imread(depth_path)
                ok = np.isfinite(z) & (z > 0)
                depth_record = dict(depth_header=depth_meta, depth_positive_fraction=float(ok.mean()),
                                    depth_positive_count=int(ok.sum()), depth_mtime_utc=utc_time(depth_path),
                                    depth_positive_min_max_mm=[float(z[ok].min()),float(z[ok].max())] if ok.any() else [],
                                    depth_mm_p05_p50_p95=np.percentile(z[ok], [5, 50, 95]).tolist() if ok.any() else [],
                                    archived_public_depth_path=str(archived_depth),archived_public_depth_defects=original_failures,
                                    isolated_projection_refresh=refresh_record)
                fresh = not failures
            else:
                failures.append("missing_public_depth")
            qa = SCRATCH_ROOT / 'agy_real_visual_qa'/(LABELS[date]+"_"+group)/(image_path.stem+".json")
            qa_record = None
            if qa.exists():
                content = json.loads(qa.read_text(encoding="utf-8-sig"))
                qa_record = dict(source=str(qa), source_image_path=content.get("image_path"),
                                 scene_summary=content.get("scene_summary"),
                                 primary_objects=content.get("primary_objects", []),
                                 content_tags=content.get("content_tags", []),
                                 material_tags=content.get("material_tags", []),
                                 qa_flags=content.get("qa_flags", []),
                                 boundary="Existing postfield visual QA; annotation appendix only, no sample exclusion or test-error selection")
            category=None
            if set_type=="real":
                # Historical QA has both list labels and nested-object JSON
                # variants. Treat them as descriptive text, not geometry.
                tags=json.dumps({k:(qa_record or {}).get(k,[]) for k in ("content_tags","primary_objects")},ensure_ascii=False).lower()
                if any(token in tags for token in ("calibration board","calibration_board","dot_grid","dot grid","circle grid","calibration_target")):
                    category="contains_calibration_target_per_existing_QA"
                elif any(token in tags for token in ("planar_board","texture board","textured board","concrete wall","rough stone slab")):
                    category="planar_or_background_texture_per_existing_QA"
                else:
                    category="mixed_object_or_background_scene_per_existing_QA" if qa_record else "unannotated_real_collection"
            frame = dict(dataset=date, batch=date, group=group, set=group, set_type=set_type,
                         category_real=category,
                         key=group+"/"+image_path.stem, name=group+"/"+image_path.stem,
                         views_path=str(image_path), depth_path=str(depth_path) if depth_path.exists() else None,
                         depth_raw_path=str(depth_path) if depth_path.exists() else None,
                         depth_fill_path=None, shape_hw=meta["shape_hw"], image_shape_hw=meta["shape_hw"],
                         image_header=meta, center_page_zero=center_page, selected_center_local_zero=4,
                         chosen_raw_pages_zero=PAGES9.tolist(), selected_pages_zero=selected_pages,
                         uv_offsets_vu=UV9.tolist(), uv_vu=UV9.tolist(),
                         image_mtime_utc=utc_time(image_path), image_bytes=image_path.stat().st_size,
                         production_KT_path=str(pose_path), production_KT_mtime_utc=utc_time(pose_path),
                         public_depth_freshness_pass=fresh, input_defects=failures,
                         existing_QA=qa_record, **depth_record,
                         **select_image_policy(image_path, meta, config))
            records.append(frame)
            frame_rows.append(frame)
        preview = make_preview(frame_rows, out/"previews"/(date+"_"+group+".png")) if set_type=="real" and frame_rows else None
        source_root=Path(entry["input_root"])
        numeric_sources=sorted(p.name for p in source_root.iterdir() if p.is_dir() and p.name.isdigit()) if source_root.is_dir() else []
        published_stems={Path(r["views_path"]).stem for r in frame_rows}
        groups.append(dict(dataset=date, group=group, set_type=set_type, public_directory=str(directory),
                           frame_count=len(frame_rows), missing_depth_keys=[x["key"] for x in frame_rows if not x["depth_path"]],
                           stale_or_domain_defect_count=sum(bool(x["input_defects"]) for x in frame_rows),
                           configured_raw_input_root=str(source_root),raw_input_root_accessible=source_root.is_dir(),
                           numeric_raw_source_count=len(numeric_sources) if source_root.is_dir() else None,
                           raw_source_without_public_prefield=sorted(set(numeric_sources)-published_stems) if source_root.is_dir() else None,
                           public_without_configured_raw_source=sorted(published_stems-set(numeric_sources)) if source_root.is_dir() else None,
                           category_counts={c:sum(r["category_real"]==c for r in frame_rows) for c in sorted(set(r["category_real"] for r in frame_rows))} if set_type=="real" else None,
                           preview=preview))
    return records, groups


def production_source_boundaries(date, field, observation):
    source_by_file = {normalize_path(p["sourceFile"]):p for p in observation["poses"]}
    paths = text_cells(field["valid_files_path"])
    center = int(np.flatnonzero(np.all(field["uv_offsets"]==0, axis=1))[0])
    impts = np.asarray(field["impts2d_valid"], dtype=np.float64)
    e33_path = IDENTITY/(date+"_strict_source_boundaries.json")
    bindings, used_rows = [], []
    if e33_path.exists():
        candidates = json.loads(e33_path.read_text(encoding="utf8"))
    else:
        # 1031 has the same explicitly source-bound primary prefix.  Each
        # boundary comes from that file's independent observation count,
        # and is validated at exact coordinates. Never divide total rows.
        candidates, cursor = [], 0
        for file_index, path in enumerate(paths):
            source = source_by_file.get(normalize_path(path))
            if source is None:
                break
            count = len(source["imagePointsMatlabXY"])
            candidates.append(dict(source_file=path, valid_file_index=file_index,
                                   row_start_0based=cursor, row_stop_exclusive=cursor+count,
                                   source_corner_count=count))
            cursor += count
    for record in candidates:
        source = source_by_file.get(normalize_path(record["source_file"]))
        if source is None:
            raise ValueError(f"E33 source is not the audited file: {record['source_file']}")
        start, stop = record["row_start_0based"], record["row_stop_exclusive"]
        ids = np.arange(start, stop)
        points = impts[ids, :, center]
        xy = np.asarray(source["imagePointsMatlabXY"], dtype=float)
        cost = np.linalg.norm(points[:, None, :]-xy[None], axis=2)
        r, c = linear_sum_assignment(cost)
        error = cost[r, c]
        if len(r)!=len(ids) or len(c)!=len(xy) or np.max(error) >= 1e-7:
            raise ValueError(f"Exact per-file primary source identity not preserved: {record['source_file']}")
        ref_ids = np.empty(len(ids), dtype=int)
        ref_ids[r] = c
        group = source["sourceSet"]
        key = group+"/"+Path(record["source_file"]).stem
        binding = dict(record)
        binding.update(key=key, audited_sl_key=source["slKey"],
                       source_center_anchor_max_px=float(error.max()),
                       source_mapping_status="exact_named_source_frame_matching", reference_corner_indices=ref_ids.tolist())
        bindings.append(binding)
        used_rows.extend(ids.tolist())
    unresolved_paths = [p for p in paths if normalize_path(p) not in {normalize_path(x["source_file"]) for x in bindings}]
    return bindings, dict(source= str(e33_path) if e33_path.exists() else "new_1031_prefix_binding_from_named_source_observations",
                          bound_frames=len(bindings), bound_rows=len(used_rows),
                          total_valid_field_files=len(paths), total_field_rows=len(impts),
                          unresolved_valid_source_paths=unresolved_paths,
                          unresolved_field_row_count=len(impts)-len(used_rows),
                          rule="Per-file observation corner count + exact source coordinate anchor; no total/count quotient or cross-file matching")


def build_corner_packet(date, config, records, observation, out):
    root = config["paths"]["output_root"]
    field_path = root/"field_calib_assets/field_calibration.mat"
    field = loadmat(field_path, variable_names=["impts2d_valid", "uv_offsets", "viewidxs", "valid_files_path",
                                               "depths_valid", "a", "b", "c", "image_size"])
    source_uv = np.asarray(field["uv_offsets"], dtype=int)
    selected = []
    for uv in UV9:
        indices = np.flatnonzero(np.all(source_uv==uv, axis=1))
        if len(indices)!=1:
            raise ValueError("Production MAT does not uniquely contain each cross9 direction")
        selected.append(int(indices[0]))
    production_pages = np.asarray(field["viewidxs"]).ravel()[selected]-1
    if not np.array_equal(production_pages, PAGES9):
        raise ValueError("Production UV/page orientation does not match selected public TIFF pages")
    bindings, boundary = production_source_boundaries(date, field, observation)
    by_path = {normalize_path(r["views_path"]):r for r in records}
    pts, depths, old_depths, frame_indices, corner_ids, mat_ids, keys, files, sample_checks = [], [], [], [], [], [], [], [], []
    for frame_index, source in enumerate(bindings):
        frame = by_path[normalize_path(source["source_file"])]
        if not frame["depth_path"]:
            raise ValueError(f"Bound checker source lacks a public SL depth: {source['source_file']}")
        ids = np.arange(source["row_start_0based"],source["row_stop_exclusive"])
        actual = field["impts2d_valid"][ids][:, :, selected].transpose(2, 0, 1)-1
        center = actual[4]
        depth_image = tifffile.imread(resolve_runtime_path(frame["depth_path"]))
        # MATLAB round for positive XY1, then MATLAB index -> numpy XY0.
        pos = np.floor(center+1+.5).astype(int)-1
        inside = ((pos[:, 0]>=0)&(pos[:, 0]<depth_image.shape[1])&
                  (pos[:, 1]>=0)&(pos[:, 1]<depth_image.shape[0]))
        public_z = np.full(len(ids), np.nan)
        public_z[inside] = depth_image[pos[inside, 1],pos[inside, 0]]
        archived_z = np.asarray(field["depths_valid"]).ravel()[ids]
        finite = np.isfinite(public_z)&np.isfinite(archived_z)
        delta = np.abs(public_z[finite]-archived_z[finite])
        sample_checks.append(dict(key=source["key"], source_file=source["source_file"], n_points=len(ids),
                                  depth_positive_count=int((public_z>0).sum()),
                                  public_Z_vs_field_depths_valid_abs_max_mm=float(delta.max()) if len(delta) else None,
                                  public_Z_vs_field_depths_valid_abs_median_mm=float(np.median(delta)) if len(delta) else None,
                                  source_center_anchor_max_px=source["source_center_anchor_max_px"],
                                  freshness_defects=frame["input_defects"]))
        pts.append(actual)
        depths.append(public_z)
        old_depths.append(archived_z)
        frame_indices.extend([frame_index]*len(ids))
        corner_ids.extend(source["reference_corner_indices"])
        mat_ids.extend(ids.tolist())
        keys.append(source["key"])
        files.append(source["source_file"])
        frame["corner_packet_frame_index"] = frame_index
    side = np.concatenate(pts, axis=1)
    z = np.concatenate(depths)
    center = side[4]
    shape = records[0]["shape_hw"]
    valid = np.isfinite(side).all(axis=2)&np.isfinite(center).all(axis=1)[None]&np.isfinite(z)[None]&(z[None]>0)
    valid &= (side[:, :, 0]>=0)&(side[:, :, 0]<=shape[1]-1)&(side[:, :, 1]>=0)&(side[:, :, 1]<=shape[0]-1)
    pose_path = root/"center_calib_assets/iniCamPose.mat"
    pose = loadmat(pose_path,variable_names=["K","T","P"])
    packet = out/date/"corner_packet.npz"
    packet.parent.mkdir(parents=True,exist_ok=True)
    temporary = packet.with_name(packet.stem+".partial.npz")
    np.savez_compressed(temporary, center_xy=center,side_xy=side,depth_mm=z,valid=valid,
                        corner_frame_index=np.asarray(frame_indices),corner_index=np.asarray(corner_ids),
                        field_mat_row_index=np.asarray(mat_ids),frame_keys=np.asarray(keys),
                        corner_source_files=np.asarray(files),uv_vu=UV9,
                        shape_hw=np.asarray(shape),image_shape_hw=np.asarray(shape),
                        center_page_zero=np.asarray(4),source_center_page_zero=np.asarray(40),
                        chosen_raw_pages_zero=PAGES9,saved_K_matlab=pose["K"],saved_T=pose["T"],saved_P=pose["P"],
                        saved_field_depths_mm=np.concatenate(old_depths),
                        frame_binding_status=np.asarray("exact_source_file_and_per_frame_center_coordinates"),
                        depth_source=np.asarray("same_source_public_SL_z_proj_nearest_MATLAB_round_at_center_XY1"),
                        xy_source=np.asarray("production_impts2d_valid_XY1_to_XY0; actual_target_positions"))
    temporary.replace(packet)
    saved = np.load(packet,allow_pickle=False)
    difference = float(np.max(np.abs(saved["side_xy"]-side)))
    if difference != 0 or np.max(np.abs(saved["side_xy"][4]-saved["center_xy"])) != 0:
        raise ValueError("Corner packet coordinate roundtrip failed")
    return dict(path=str(packet),field_mat=str(field_path),center_pose_mat=str(pose_path),
                frame_count=len(keys),point_count=len(z),valid_view_corner_count=int(valid.sum()),
                frame_keys=keys,source_boundary=boundary,source_bindings=bindings,
                depth_checks=sample_checks,packet_coordinate_roundtrip_max_px=difference,
                field_depths_public_Z_abs_max_mm=max(x["public_Z_vs_field_depths_valid_abs_max_mm"] for x in sample_checks),
                actual_target_image_anchor=image_target_coordinate_anchor(bindings,field,selected),
                depth_geometry_reference="production center K/T used by public projection; not E25/E33 outer-fold reference K/T",
                whole_reference_chain_train_only=False)


def prepare_dataset(date,out,observations,refresh_stale=False):
    config = load_config("configs.dataset_"+date)
    root = config["paths"]["output_root"]
    pose_path = root/"center_calib_assets/iniCamPose.mat"
    pose = loadmat(pose_path,variable_names=["K","T","P"])
    frames,groups = enumerate_frames(date,config,pose_path,out,refresh_stale)
    packet = build_corner_packet(date,config,frames,observations[date],out)
    missing_corners = [r["key"] for r in frames if r["set_type"]=="checker" and "corner_packet_frame_index" not in r]
    record = dict(dataset=date,config="configs.dataset_"+date,output_root=str(root),groups=groups,
                  natural_frame_count=sum(r["set_type"]=="real" for r in frames),
                  checker_image_frame_count=sum(r["set_type"]=="checker" for r in frames),
                  production_KT_path=str(pose_path),production_KT_mtime_utc=utc_time(pose_path),
                  K=pose["K"].tolist(),T=pose["T"].tolist(),P=pose["P"].tolist(),
                  frozen_geometry_reference="All public Z and corner packet use stored production center K/T; the E33 trainfold chain is not mixed into this experiment",
                  geometry_sources=dict(public_projection_source=str(REPO/"algorithms/depth_projection/project_depth.py"),
                                        field_corner_source=str(REPO/"algorithms/field_calib_matlab/run_field_calibration.m"),
                                        source_observations=str(OBS)),
                  source_intrinsic_reuse=config.get("center_calib",{}).get("intrinsic_source"),
                  optical_coordinate_status=dict(config_lens_focal_mm=1000*config["checkerboard"]["center_focal_m"],
                                                 config_sensor_pixel_pitch_um=1e6*config["checkerboard"]["pixel_size_m"],
                                                 native_public_image_shapes_hw=sorted({tuple(r["shape_hw"]) for r in frames}),
                                                 angular_grid_Nnum=config["preprocess"]["Nnum"],
                                                 source_flip_h=config["preprocess"]["flip_h"],source_flip_w=config["preprocess"]["flip_w"],
                                                 boundary="Config defines extraction/coordinate state; physical focus and mount precision are not re-measured by this input preparation"),
                  primary_nominal_square_mm=observation_nominal(observations[date]),
                  nominal_scale_boundary="Historical board nominal is retained, not a new physical length metrology result; secondary boards inherit no primary nominal",
                  corner_packet=packet,checker_images_without_bound_corner_packet=missing_corners,
                  input_defect_count=sum(bool(r["input_defects"]) for r in frames))
    return record,frames


def observation_nominal(observation):
    return observation.get("nominalSquareSizeMm")


def input_checks(manifest,out):
    """Validate the actual delivered coordinate/reference/coverage interface."""
    rows=[]
    keys=set()
    for frame in manifest["frames"]:
        identity=(frame["dataset"],frame["key"])
        if identity in keys:
            raise ValueError(f"Duplicate per-batch frame identity: {identity}")
        keys.add(identity)
        if not frame["depth_path"] or frame["input_defects"]:
            raise ValueError(f"Selected depth has unresolved input defects: {identity}")
        depth=resolve_runtime_path(frame["depth_path"])
        if depth.stat().st_mtime<max(Path(frame["views_path"]).stat().st_mtime,
                                    Path(frame["production_KT_path"]).stat().st_mtime):
            raise ValueError(f"Selected reference is stale at delivery: {identity}")
    for dataset in manifest["datasets"]:
        meta=dataset["corner_packet"]
        packet=np.load(resolve_runtime_path(meta["path"]),allow_pickle=False)
        if not np.array_equal(packet["uv_vu"],UV9):
            raise ValueError("Delivered packet angular unit/order drifted")
        if packet["side_xy"].shape!=(9,len(packet["center_xy"]),2):
            raise ValueError("Delivered packet dimensions are not V,P,XY")
        corner_frames=packet["frame_keys"].tolist()
        if not all((dataset["dataset"],key) in keys for key in corner_frames):
            raise ValueError("Corner source frame cannot bind to the delivered image roster")
        frames=[x for x in manifest["frames"] if x["dataset"]==dataset["dataset"]]
        refreshed=[x for x in frames if x.get("isolated_projection_refresh")]
        k,t,p=packet["saved_K_matlab"],packet["saved_T"],packet["saved_P"]
        pose_error=float(np.max(np.abs(k@t[:3]-p)))
        if pose_error>1e-7:
            raise ValueError("Production P and K/T are not the same numeric reference")
        depth_domains={}
        for set_type in ("checker","real"):
            ff=[r for r in frames if r["set_type"]==set_type]
            depth_domains[set_type]=dict(frame_count=len(ff),
                                         selected_depth_positive_fraction_min_max=[min(r["depth_positive_fraction"] for r in ff),max(r["depth_positive_fraction"] for r in ff)],
                                         per_frame_positive_depth_p05_min_to_p95_max_mm=[min(r["depth_mm_p05_p50_p95"][0] for r in ff),max(r["depth_mm_p05_p50_p95"][2] for r in ff)])
        corner_positive=packet["depth_mm"][np.isfinite(packet["depth_mm"])&(packet["depth_mm"]>0)]
        rows.append(dict(dataset=dataset["dataset"],natural_frames=dataset["natural_frame_count"],
                         checker_image_frames=dataset["checker_image_frame_count"],
                         corner_source_frames=len(corner_frames),corner_points=len(packet["depth_mm"]),
                         corner_valid_view_points=int(packet["valid"].sum()),
                         bound_primary_center_max_error_px=max(x["source_center_anchor_max_px"] for x in meta["source_bindings"]),
                         P_equals_KT_max_abs=pose_error,refreshed_projection_count=len(refreshed),
                         selected_depth_freshness_defects=0,
                         archived_depth_freshness_defects=sum(bool(x.get("archived_public_depth_defects")) for x in frames),
                         corner_depth_vs_saved_field_Z_max_mm=meta["field_depths_public_Z_abs_max_mm"],
                         depth_domains=depth_domains,
                         corner_depth_positive_p05_p50_p95_mm=np.percentile(corner_positive,[5,50,95]).tolist(),
                         corner_depth_positive_min_max_mm=[float(corner_positive.min()),float(corner_positive.max())],
                         optical_coordinate_status=dataset["optical_coordinate_status"],
                         actual_target_image_anchor=meta.get("actual_target_image_anchor"),
                         unbound_checker_images=dataset["checker_images_without_bound_corner_packet"],
                         source_row_boundary=meta["source_boundary"]))
    if set(x["dataset"] for x in rows)==set(DATASETS):
        if manifest["natural_frame_count"]!=247 or manifest["checker_image_frame_count"]!=221:
            raise ValueError("Full five-batch published frame denominator changed")
    raw_missing=[dict(dataset=d["dataset"],group=g["group"],stems=g["raw_source_without_public_prefield"]) for d in manifest["datasets"] for g in d["groups"] if g.get("raw_source_without_public_prefield")]
    inaccessible=[dict(dataset=d["dataset"],group=g["group"],configured_source=g["configured_raw_input_root"]) for d in manifest["datasets"] for g in d["groups"] if not g.get("raw_input_root_accessible")]
    result=dict(natural_published_frames=manifest["natural_frame_count"],checker_published_frames=manifest["checker_image_frame_count"],
                total_frames=len(manifest["frames"]),bound_corner_frames=sum(x["corner_source_frames"] for x in rows),
                total_corner_points=sum(x["corner_points"] for x in rows),datasets=rows,
                natural_groups=[g for d in manifest["datasets"] for g in d["groups"] if g["set_type"]=="real"],
                boundaries=dict(fresh_selected_public_or_staging_depth_frames=len(manifest["frames"]),
                                stale_repaired_staging_projection_count=sum(x["refreshed_projection_count"] for x in rows),
                                excluded_from_published_image_roster=raw_missing,
                                unknown_corner_source_boundary=[dict(dataset=x["dataset"],details=x["source_row_boundary"]) for x in rows if x["source_row_boundary"]["unresolved_field_row_count"]],
                                checker_images_without_bound_corner_packet=[dict(dataset=x["dataset"],keys=x["unbound_checker_images"]) for x in rows if x["unbound_checker_images"]],
                                configured_raw_roots_unavailable=inaccessible),
                reference_boundary="Stored production K/T frozen; no outer-fold K/T was substituted; no independent absolute-depth accuracy claim")
    write_json(out/"input_checks.json",result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets",nargs="+",choices=DATASETS,default=list(DATASETS))
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--refresh-stale",action="store_true",help="Project native inputs into derived staging; never overwrite public depth")
    args = parser.parse_args()
    observations = {d["dataset"]:d for d in json.loads(OBS.read_text(encoding="utf8"))["datasets"]}
    destination = args.out/"manifest.json"
    manifest = json.loads(destination.read_text(encoding="utf8")) if destination.exists() else dict(
        schema="natural_texture_e38_inputs_v1",operation="derived input manifests/corner packets/previews only; source/production read-only",
        datasets=[],frames=[], coordinate_contract=dict(pixels="zero-based XY in actual public image domain",
                                                       uv="[v,u] center-relative angular integer steps",
                                                       observed_delta="side_xy-center_xy",field_correction="observed_delta-field(side_xy)",
                                                       depths="LF optical-axis Z in mm under frozen production K/T"),
        source_page_contract=dict(selected_raw_pages_zero=PAGES9.tolist(),selected_uv_vu=UV9.tolist(),
                                  selected_center_local_zero=4,public81_center_page_zero=40,
                                  source=str(REPO/"configs/contracts.py")+"::resolve_viewidxs/viewidxs_to_uvs"))
    for date in args.datasets:
        record,frames = prepare_dataset(date,args.out,observations,args.refresh_stale)
        # Each batch may take minutes. Merge against the latest completed
        # batch manifest immediately before the atomic write, so a resumed
        # preparation does not restore an old multi-batch snapshot.
        if destination.exists():
            manifest=json.loads(destination.read_text(encoding="utf8"))
        manifest["datasets"] = [r for r in manifest["datasets"] if r["dataset"]!=date]+[record]
        manifest["frames"] = [r for r in manifest["frames"] if r["dataset"]!=date]+frames
        manifest["datasets"].sort(key=lambda r:r["dataset"])
        manifest["frames"].sort(key=lambda r:(r["dataset"],r["set_type"],r["key"]))
        manifest["natural_frame_count"] = sum(r["set_type"]=="real" for r in manifest["frames"])
        manifest["checker_image_frame_count"] = sum(r["set_type"]=="checker" for r in manifest["frames"])
        write_json(destination,manifest)
        print(json.dumps(dict(dataset=date,natural_frames=record["natural_frame_count"],
                              checker_images=record["checker_image_frame_count"],
                              corner_frames=record["corner_packet"]["frame_count"],
                              corner_depth_vs_public_Z_max_mm=record["corner_packet"]["field_depths_public_Z_abs_max_mm"],
                              input_defects=record["input_defect_count"],manifest=str(destination)),ensure_ascii=False),flush=True)
    checks=input_checks(manifest,args.out)
    print(json.dumps(dict(delivered_natural=checks["natural_published_frames"],
                          delivered_checker=checks["checker_published_frames"],
                          bound_corner_frames=checks["bound_corner_frames"],checks=str(args.out/"input_checks.json")),ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
