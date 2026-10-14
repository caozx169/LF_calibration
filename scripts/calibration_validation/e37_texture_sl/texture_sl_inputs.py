"""Prepare read-only legacy texture/SL inputs; never rewrite source assets.

Archived displacement signs differ by asset version: 41013 is side-center,
while 41111/41126 are center-side, all in MATLAB XY1 coordinates.  Packets
export measured XY0 side coordinates, retaining the original MAT frame axis.
Chosen pages are recovered against actual 81-page source intensities, then
converted with the source realign/imwriteTFmeta row/column angular contract.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT, resolve_runtime_path

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
import tifffile
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[3]
DEFAULT_OUT = RUNS_ROOT / 'calibration/20261009_texture_sl_e37/inputs'
SOURCE_ROOT = Path("D:/BBNC/Dataset")
OBSERVATIONS = RUNS_ROOT / 'calibration/20260930_all_sl/camera_observations.json'
DATES = ("20241013", "20241111", "20241126")
LEGACY = Path("D:/BBNC/LF_calibration")
# These are asset-version facts established by actual selected-page image
# localization.  The current legacy producer source alone cannot distinguish
# the 41013 side-minus-center archive from the later center-minus-side files.
DISPARITY_TO_SIDE_SIGN = {"20241013": 1, "20241111": -1, "20241126": -1}


def json_write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")
    temporary.replace(path)


def number_paths(path: Path) -> list[Path]:
    return sorted(p for p in path.glob("*.tif") if re.fullmatch(r"\d+\.tif", p.name))


def image_header(path: Path) -> dict:
    with tifffile.TiffFile(path) as tf:
        return dict(pages=len(tf.pages), shape_hw=list(tf.pages[0].shape),
                    dtype=str(tf.pages[0].dtype))


def texture_vector(array: np.ndarray) -> np.ndarray:
    """Local high frequencies remove spatially slow White gain differences."""
    h, w = array.shape
    vectors = []
    for fy, fx in ((.33, .33), (.5, .5), (.67, .67)):
        y, x = int(h * fy), int(w * fx)
        patch = array[y-48:y+48, x-48:x+48].astype(np.float64)
        patch = np.nan_to_num(patch)
        patch -= gaussian_filter(patch, 3)
        v = patch.ravel()
        vectors.append(v / max(float(np.linalg.norm(v)), 1e-12))
    return np.concatenate(vectors) / np.sqrt(len(vectors))


def vectors_from_pages(path: Path, indices=None) -> np.ndarray:
    with tifffile.TiffFile(path) as tf:
        indices = range(len(tf.pages)) if indices is None else indices
        return np.stack([texture_vector(tf.pages[int(i)].asarray()) for i in indices])


def recover_page_mapping(chosen: Path, raw: Path) -> dict:
    chosen_v = vectors_from_pages(chosen)
    raw_v = vectors_from_pages(raw)
    if len(raw_v) != 81:
        raise ValueError(f"Expected source 81 angular pages: {raw}")
    scores = chosen_v @ raw_v.T
    indices = scores.argmax(axis=1)
    best = scores[np.arange(len(indices)), indices]
    gaps = np.sort(scores, axis=1)[:, -1] - np.sort(scores, axis=1)[:, -2]
    if len(set(indices)) != len(indices) or best.min() < .90 or gaps.min() <= 1e-6:
        raise ValueError(f"Ambiguous chosen/raw mapping: {chosen}, r={best.min()}, gap={gaps.min()}")
    return dict(chosen_path=str(chosen), raw_path=str(raw),
                chosen_raw_pages_zero=indices.tolist(), correlation_by_page=best.tolist(),
                runner_up_gap_by_page=gaps.tolist())


def native_projection_anchor(prefix: Path, matrix_p, raw, fill) -> dict:
    xyz_images = [tifffile.imread(prefix.with_name(prefix.name + "_" + a + ".tif"))
                  for a in ("x", "y", "z")]
    sy, sx = np.mgrid[0:xyz_images[0].shape[0]:8, 0:xyz_images[0].shape[1]:8]
    xyz = np.stack([a[sy, sx] for a in xyz_images], axis=-1).reshape(-1, 3)
    valid = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0)
    xyz = xyz[valid]
    projected = np.c_[xyz, np.ones(len(xyz))] @ matrix_p.T
    xy = projected[:, :2] / projected[:, 2:]
    result = dict(native_sampling_stride_px=8, sampled_native_positive_xyz_count=len(xyz))
    for name, coordinates in (("P_XY", xy), ("P_swapXY", xy[:, ::-1])):
        # Historical projected image coordinates are MATLAB one-based.
        positions = np.floor(coordinates + .5).astype(int) - 1
        inside = ((positions[:, 0] >= 0) & (positions[:, 0] < raw.shape[1]) &
                  (positions[:, 1] >= 0) & (positions[:, 1] < raw.shape[0]) &
                  (projected[:, 2] > 0))
        positions = positions[inside]
        expected_z = projected[inside, 2]
        record = dict(projected_inside_count=int(inside.sum()))
        for depth_name, depth in (("raw", raw), ("fill", fill)):
            sampled_z = depth[positions[:, 1], positions[:, 0]]
            ok = np.isfinite(sampled_z) & (sampled_z > 0)
            error = np.abs(sampled_z[ok] - expected_z[ok])
            record[depth_name] = dict(positive_count=int(ok.sum()), positive_fraction=float(ok.mean()),
                                     z_abs_error_p10_p50_p90_mm=np.percentile(error, [10, 50, 90]).tolist(),
                                     z_match_lt0p01_fraction=float(np.mean(error < .01)))
        result[name] = record
    result["verified_archived_projection_contract"] = "LF_XY1=[(P_SLxyz)_y/Z,(P_SLxyz)_x/Z]; LF_Z_mm=(P_SLxyz)_3"
    result["boundary"] = "Checks native SL to archived sidecar geometry/version, not independent T accuracy or temporal synchronization"
    return result


def depth_statistics(raw_path: Path, fill_path: Path, shape_hw, native_prefix, matrix_p) -> dict:
    raw = tifffile.imread(raw_path)
    fill = tifffile.imread(fill_path)
    if list(raw.shape) != shape_hw or fill.shape != raw.shape:
        raise ValueError(f"Projected depths disagree with LF native domain: {raw_path}")
    rv = np.isfinite(raw) & (raw > 0)
    fv = np.isfinite(fill) & (fill > 0)
    common = rv & fv
    d = np.abs(fill[common] - raw[common])
    result = dict(raw_positive_count=int(rv.sum()), fill_positive_count=int(fv.sum()),
                raw_positive_fraction=float(rv.mean()), fill_positive_fraction=float(fv.mean()),
                fill_only_positive_count=int((fv & ~rv).sum()),
                raw_z_p05_p50_p95_mm=np.percentile(raw[rv], [5, 50, 95]).tolist(),
                fill_z_p05_p50_p95_mm=np.percentile(fill[fv], [5, 50, 95]).tolist(),
                raw_fill_absolute_difference_on_common_p50_p95_mm=np.percentile(d, [50, 95]).tolist())
    result["native_SL_projection_anchor"] = native_projection_anchor(native_prefix, matrix_p, raw, fill)
    return result


def patch_ncc(image: np.ndarray, xy: np.ndarray, ref: np.ndarray) -> np.ndarray:
    yy, xx = np.meshgrid(np.arange(-5, 6), np.arange(-5, 6), indexing="ij")
    mx = (xy[:, 0, None] + xx.ravel()).astype(np.float32)
    my = (xy[:, 1, None] + yy.ravel()).astype(np.float32)
    patches = cv2.remap(image.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REFLECT_101).astype(np.float64)
    patches -= patches.mean(axis=1, keepdims=True)
    patches /= np.maximum(np.linalg.norm(patches, axis=1, keepdims=True), 1e-12)
    if ref is None:
        return patches
    return np.sum(patches * ref, axis=1)


def sign_image_anchor(refpoints, disparities, frame_keys, root, center_page) -> dict:
    scores_minus, scores_plus = [], []
    checked_sources = []
    chosen = root / "lf/calibration/checkboard/chosenviews"
    for f in sorted(set((0, len(frame_keys)//2, len(frame_keys)-1))):
        key = frame_keys[f].split("/")[-1]
        path = chosen / (key + ".tif")
        if not path.exists():
            continue
        with tifffile.TiffFile(path) as tf:
            checked_sources.append(dict(mat_frame_axis_zero=f, frame_key=str(frame_keys[f]),
                                        source_file=str(path), center_page_zero=center_page,
                                        selected_page_count=len(tf.pages), shape_hw=list(tf.pages[0].shape)))
            center = tf.pages[center_page].asarray()
            xy = refpoints[:, :, f] - 1
            corner_ids = np.linspace(0, len(xy)-1, min(35, len(xy))).astype(int)
            r = patch_ncc(center, xy[corner_ids], None)
            for v in range(len(disparities)):
                if v == center_page:
                    continue
                delta = disparities[v, corner_ids, :, f]
                good = np.isfinite(delta).all(axis=1) & (np.linalg.norm(delta, axis=1) >= .20)
                if not good.any():
                    continue
                image = tf.pages[v].asarray()
                scores_minus.extend(patch_ncc(image, xy[corner_ids][good]-delta[good], r[good]).tolist())
                scores_plus.extend(patch_ncc(image, xy[corner_ids][good]+delta[good], r[good]).tolist())
    minus, plus = np.asarray(scores_minus), np.asarray(scores_plus)
    if not len(minus):
        return dict(status="not_executed_no_bound_corner_source")
    differences = minus - plus
    return dict(status="executed", n_patches=int(len(minus)), source_files_checked=checked_sources,
                ref_minus_disparity_ncc_median=float(np.median(minus)),
                ref_plus_disparity_ncc_median=float(np.median(plus)),
                ncc_difference_median=float(np.median(differences)),
                minus_wins_gt_0p01=int((differences > .01).sum()),
                plus_wins_gt_0p01=int((differences < -.01).sum()),
                ties_within_0p01=int((np.abs(differences) <= .01).sum()),
                boundary="Two literal coordinate hypotheses measured on actual selected checker pages, before any depth/field fitting; current producer source is not assumed valid for all asset versions")


def synthetic_coordinate_anchor() -> dict:
    xy0 = np.array([[18.25, 21.75], [37.5, 32.125]], dtype=np.float64)
    displacement = np.array([[1.5, -.75], [-.375, 1.125]])
    ref1 = xy0 + 1
    version_errors = {}
    for sign in (-1, 1):
        stored = displacement / sign
        side0 = ref1 + sign * stored - 1
        version_errors[str(sign)] = float(np.max(np.abs(side0 - (xy0 + displacement))))
    error = max(version_errors.values())
    h, w = 64, 72
    y, x = np.mgrid[:h, :w]
    center = (3*x + 7*y + 13).astype(np.float32)
    shift = np.array([.75, -1.25])
    side = (3*(x-shift[0]) + 7*(y-shift[1]) + 13).astype(np.float32)
    mx = (x + shift[0]).astype(np.float32)
    my = (y + shift[1]).astype(np.float32)
    restored = cv2.remap(side, mx, my, cv2.INTER_LINEAR)
    warp_error = float(np.max(np.abs(restored[3:-3,3:-3]-center[3:-3,3:-3])))
    if error != 0 or warp_error > 1e-5:
        raise ValueError("Synthetic XY0/XY1 and center-minus-side sampling anchor failed")
    return dict(xy_base_and_disparity_sign_max_abs_error_px=error,
                asset_version_sign_errors_px=version_errors,
                known_subpixel_target_sampling_max_abs_error=warp_error,
                formula="side_xy0=refpoints_xy1+asset_version_sign*archived_disparitys-1; sample side at center+observed_delta")


def make_corner_packet(date, root, out, dataset_observation, uv, shape_hw, center_page) -> dict:
    mat_path = root / "lf/calibration/disp_depth_pairs.mat"
    data = loadmat(mat_path)
    ref = np.asarray(data["refpoints"], dtype=np.float64)
    disparity = np.asarray(data["disparitys"], dtype=np.float64)
    z = np.asarray(data["pointsdepth"], dtype=np.float64)
    views, corners, dims, frames = disparity.shape
    if dims != 2 or ref.shape != (corners, 2, frames) or z.shape != (corners, frames):
        raise ValueError(f"Inconsistent archived MAT arrays: {mat_path}")
    if views != len(uv):
        raise ValueError("Texture and corner selected angular page counts disagree")
    if np.nanmax(np.abs(disparity[center_page])) != 0:
        raise ValueError("Recovered center page does not match archived zero-disparity page")
    observed = np.load(resolve_runtime_path(dataset_observation["numericNPZ"]), allow_pickle=False)
    observed_xy = observed["image_points_matlab_xy_PNx2"]
    cost = np.empty((frames, len(observed_xy)))
    for i in range(frames):
        for j in range(len(observed_xy)):
            a = ref[:, :, i]
            b = observed_xy[j]
            cost[i, j] = np.nanmedian(np.sqrt(np.sum((a-b)**2, axis=1))) if b.shape == a.shape else np.inf
    rr, cc = linear_sum_assignment(cost)
    row_best = np.sort(cost, axis=1)
    gap = row_best[:, 1] - row_best[:, 0]
    bound = len(rr) == frames and np.max(cost[rr, cc]) < .1 and np.min(gap) > 1
    if bound:
        lookup = np.empty(frames, dtype=int)
        lookup[rr] = cc
        frame_keys = observed["sl_keys"][lookup].astype(str)
        source_files = observed["source_files"][lookup].astype(str)
        binding = "source_file_verified_by_unique_camera_observation_coordinate_match"
    else:
        frame_keys = np.array([f"mat_frame_axis/{i}" for i in range(frames)])
        source_files = np.array([""] * frames)
        binding = "mat_axis_only_unbound_source_file"
    image_sign = sign_image_anchor(ref, disparity, frame_keys, root, center_page) if bound else dict(status="source_unbound")
    target_sign = DISPARITY_TO_SIDE_SIGN[date]
    if image_sign["status"] != "executed":
        raise ValueError(f"No actual image evidence for archived displacement sign: {date}")
    desired = "plus_wins_gt_0p01" if target_sign == 1 else "minus_wins_gt_0p01"
    opposite = "minus_wins_gt_0p01" if target_sign == 1 else "plus_wins_gt_0p01"
    if image_sign[desired] < .95 * image_sign["n_patches"] or image_sign[opposite] != 0:
        raise ValueError(f"Asset-version sign not supported by source-image evidence: {date}")
    center_xy = ref.transpose(2, 0, 1).reshape(-1, 2) - 1
    side_xy = (ref[None]+target_sign*disparity).transpose(0, 3, 1, 2).reshape(views, -1, 2) - 1
    depth = z.T.reshape(-1)
    h, w = shape_hw
    valid = np.isfinite(side_xy).all(axis=2) & np.isfinite(center_xy).all(axis=1)[None]
    valid &= np.isfinite(depth)[None] & (depth[None] > 0)
    valid &= (side_xy[:, :, 0] >= 0) & (side_xy[:, :, 0] <= w-1)
    valid &= (side_xy[:, :, 1] >= 0) & (side_xy[:, :, 1] <= h-1)
    valid &= ((center_xy[:, 0] >= 0) & (center_xy[:, 0] <= w-1) &
              (center_xy[:, 1] >= 0) & (center_xy[:, 1] <= h-1))[None]
    pose = loadmat(root / "lf/calibration/iniCamPose.mat", variable_names=["K", "P", "T"])
    coefficients = np.array([float(np.asarray(data[n]).squeeze()) for n in ("a", "b", "c")])
    path = out / date / "corner_packet.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_packet = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(temporary_packet, center_xy=center_xy, side_xy=side_xy, depth_mm=depth,
                        corner_frame_index=np.repeat(np.arange(frames), corners),
                        corner_index=np.tile(np.arange(corners), frames),
                        frame_keys=frame_keys, corner_source_files=source_files,
                        uv_vu=np.asarray(uv, dtype=np.float64), valid=valid,
                        shape_hw=np.asarray(shape_hw), image_shape_hw=np.asarray(shape_hw),
                        center_page_zero=np.asarray(center_page),
                        archived_disparity_to_side_sign=np.asarray(target_sign),
                        initial_a_b_c_legacy=coefficients,
                        saved_K_matlab=pose["K"], saved_P=pose["P"], saved_T=pose["T"],
                        frame_binding_status=np.asarray(binding),
                        depth_source=np.asarray("archived_P_times_SLxyz_LF_Z_mm"),
                        xy_source=np.asarray(f"archived_refpoints_XY1_plus_{target_sign}_times_disparitys; exported_XY0"))
    temporary_packet.replace(path)
    loaded = np.load(path, allow_pickle=False)
    packet_roundtrip = float(np.max(np.abs(loaded["side_xy"] - side_xy)))
    reconstructed_disparity = (loaded["side_xy"] - center_xy[None]) / target_sign
    archived = disparity.transpose(0, 3, 1, 2).reshape(views, -1, 2)
    sign_roundtrip = float(np.max(np.abs(reconstructed_disparity-archived)))
    uv_xy = np.asarray(uv)[:, ::-1]
    noncenter = np.linalg.norm(uv_xy, axis=1) > 0
    norm_delta = np.einsum("vpd,vd->vp", side_xy[noncenter]-center_xy, uv_xy[noncenter]) / np.sum(uv_xy[noncenter]**2, axis=1)[:, None]
    initial_curve = coefficients[0] / (depth+coefficients[1]) + coefficients[2]
    actual_mae = float(np.nanmean(np.abs(norm_delta-initial_curve)))
    reverse_mae = float(np.nanmean(np.abs(norm_delta+initial_curve)))
    return dict(path=str(path), source_mat=str(mat_path),
                mat_arrays={k:list(np.shape(v)) for k,v in data.items() if not k.startswith("__")},
                corners_per_frame=corners, frame_count=frames, point_count=len(depth),
                frame_binding_status=binding, frame_keys=frame_keys.tolist(),
                frame_match_median_error_px=float(np.median(cost[rr, cc])),
                frame_match_max_median_error_px=float(np.max(cost[rr, cc])),
                frame_match_smallest_runner_up_gap_px=float(np.min(gap)),
                valid_view_corner_count=int(valid.sum()),
                initial_a_b_c_legacy=coefficients.tolist(),
                archived_disparity_to_side_sign=target_sign,
                archived_disparity_semantics="side_minus_center" if target_sign==1 else "center_minus_side",
                legacy_coefficient_sign="Pair MAT initialization and later coef.mat are distinct saved assets; no blanket sign-conversion rule or claim of identical fit. Main fitting uses measured side-center.",
                pair_initial_curve_vs_measured_side_center=dict(as_written_disparity_mae_px=actual_mae, sign_reversed_disparity_mae_px=reverse_mae),
                depth_source="archived_P_times_SLxyz_LF_Z_mm",
                reference_chain="frozen archived K/T; not a train-only full-calibration validation",
                packet_roundtrip_max_abs_error_px=packet_roundtrip,
                disparity_sign_roundtrip_max_abs_error_px=sign_roundtrip,
                image_sign_anchor=image_sign)


def prepare_dataset(date: str, out: Path, observations: dict, mapping_reps: int) -> tuple[dict, list]:
    root = SOURCE_ROOT / date
    chosen_root = root / "lf/calibration/characterboard/chosenviews"
    paths = number_paths(chosen_root)
    reps = np.unique(np.linspace(0, len(paths)-1, min(mapping_reps, len(paths))).astype(int))
    recovered = [recover_page_mapping(paths[i], root/"raw/lf/characterboard"/paths[i].name) for i in reps]
    mapping = recovered[0]["chosen_raw_pages_zero"]
    if any(r["chosen_raw_pages_zero"] != mapping for r in recovered):
        raise ValueError(f"Within-batch selected page order changed: {date}")
    if 40 not in mapping:
        raise ValueError(f"No 9x9 center in selected stack: {date}")
    center = mapping.index(40)
    # realign stores angular (row,column); imwriteTFmeta flattens
    # (row-1)*N + column.  Thus v=row, u=column in this exported stack.
    uv = [[i//9 - 4, i%9 - 4] for i in mapping]
    shape = image_header(paths[0])["shape_hw"]
    matrix_p = loadmat(root/"lf/calibration/iniCamPose.mat", variable_names=["P"])["P"]
    frames = []
    for p in paths:
        h = image_header(p)
        if h["shape_hw"] != shape or h["pages"] != len(mapping):
            raise ValueError(f"Within-batch image-domain mismatch: {p}")
        raw_views = root / "raw/lf/characterboard" / p.name
        scores = np.sum(vectors_from_pages(p) * vectors_from_pages(raw_views, mapping), axis=1)
        if scores.min() < .90:
            raise ValueError(f"Selected/raw correspondence failed in {p}: {scores.min()}")
        dr, df = p.with_name(p.stem+"_z_raw.tif"), p.with_name(p.stem+"_z_fill.tif")
        warp = p.with_name(p.stem+"_warp.tif")
        native_prefix = root/"raw/depth/characterboard"/p.stem
        frames.append(dict(dataset=date, key="characterboard/"+p.stem,
                           views_path=str(p), raw_views_path=str(raw_views),
                           depth_raw_path=str(dr), depth_fill_path=str(df),
                           shape_hw=shape, center_page_zero=center, uv_offsets_vu=uv,
                           chosen_raw_pages_zero=mapping, warp_path=str(warp) if warp.exists() else None,
                           source_page_match_min_highpass_correlation=float(scores.min()),
                           source_native_sl_xyz_prefix=str(native_prefix),
                           depth_statistics=depth_statistics(dr, df, shape, native_prefix, matrix_p)))
    packet = make_corner_packet(date, root, out, observations[date], uv, shape, center)
    observed = observations[date]
    old_assets = {name:str(root/"lf/calibration"/name) for name in
                  ("iniCamPose.mat", "disp_depth_pairs.mat", "shiftmap.mat", "coef.mat")
                  if (root/"lf/calibration"/name).exists()}
    nominal = observed["nominalSquareSizeMm"]
    return dict(dataset=date, texture_frame_count=len(frames), shape_hw=shape,
                center_page_zero=center, uv_offsets_vu=uv, chosen_raw_pages_zero=mapping,
                page_mapping_recovery=recovered,
                page_mapping_provenance=[str(LEGACY/"utils/realign.m"),
                                         str(LEGACY/"utils/imwriteTFmeta.m"),
                                         str(LEGACY/"script/extractview.m")],
                old_assets=old_assets, corner_packet=packet,
                nominal_square_size_mm=nominal,
                scale_status="nominal40mm_vs_SL_about20p051mm_archived_conflict_not_adjudicated" if date=="20241126" else "archived_nominal_not_independently_certified",
                saved_K_numeric_match_to_camera_observations_max_abs=float(np.max(np.abs(
                    loadmat(root/"lf/calibration/iniCamPose.mat", variable_names=["K"])["K"] - np.asarray(observed["camera"]["K"])))),
                K_training_source=dict(primary_set="checkboard", evidence=observed.get("nominalAssociationEvidence"),
                                       boundary="41111/41126 saved camera patterns exactly associated to checker frames; 41013 chosen/raw photometric change prevents exact saved-pose identity"),
                T_training_source=dict(source_family="checkerboard_correspondences_in_source_code",
                                       exact_saved_T_training_roster="not_stored_in_iniCamPose_numeric_variables",
                                       source=str(LEGACY/"script/structurelight_stereo_calib.m"),
                                       boundary="Source detects checker corners and samples SL XYZ; current script hardcodes a later root, so historical T subset membership is not independently recoverable"),
                source_depth_semantics="Archived raw/fill numerically use LF_XY1=[P_y/Z,P_x/Z], Z=P_3*SLxyz; current source version differs. Raw/fill have separate support; filled pixels are not independent native SL measurements"), frames


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=DATES, default=list(DATES))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--mapping-reps", type=int, default=3)
    args = parser.parse_args()
    observations = {d["dataset"]:d for d in json.loads(OBSERVATIONS.read_text(encoding="utf8"))["datasets"]}
    path = args.out / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf8")) if path.exists() else dict(
        schema="texture_sl_e37_inputs_v1", operation="read source assets; write only derived input manifests and numeric corner packets",
        source_observation_manifest=str(OBSERVATIONS), datasets=[], frames=[],
        coordinate_contract=dict(pixels="zero-based XY", uv="relative center angular steps [v,u] in selected TIFF page order",
                                 depth="LF optical-axis Z in mm", observed_delta="side_xy-center_xy", corrected_delta="observed_delta-field(side_xy)"),
        synthetic_anchor=synthetic_coordinate_anchor())
    manifest["synthetic_anchor"] = synthetic_coordinate_anchor()
    for date in args.datasets:
        dataset, frames = prepare_dataset(date, args.out, observations, args.mapping_reps)
        manifest["datasets"] = [d for d in manifest["datasets"] if d["dataset"]!=date] + [dataset]
        manifest["frames"] = [d for d in manifest["frames"] if d["dataset"]!=date] + frames
        manifest["datasets"].sort(key=lambda d:d["dataset"])
        manifest["frames"].sort(key=lambda d:(d["dataset"],d["key"]))
        manifest["texture_frame_count"] = len(manifest["frames"])
        json_write(path, manifest)
        print(json.dumps(dict(dataset=date, texture_frames=len(frames), corner_frames=dataset["corner_packet"]["frame_count"],
                              center_page_zero=dataset["center_page_zero"], chosen_raw_pages_zero=dataset["chosen_raw_pages_zero"],
                              packet=dataset["corner_packet"]["path"], manifest=str(path)), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
