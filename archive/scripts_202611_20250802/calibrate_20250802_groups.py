"""Fit and compare five 20250802 K/D and SL-to-LF rigid transforms.

Consumes file-bound detections from the prior audit. All outputs are isolated;
no source data, canonical calibration, disparity curve or field is changed.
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
import tifffile

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.calibration_validation.common.validate_pnp_sl_reference import (
    calibrate, clean, orientations, pnp, project, rigid,
)


GROUPS = [f"checkboard_pose{i}" for i in (1, 2, 3, 6, 7)]
FIFTY_GROUPS = GROUPS[:-1]
SIZE = (1035, 775)
# Exact MATLAB generateCheckerboardPoints([9,12],40) x-major/y-fast order.
BOARD = np.array([(x * 40., y * 40., 0.) for x in range(11) for y in range(8)])
GRID = np.arange(88).reshape(8, 11)
PERMS = [(name, grid.ravel(order="F")) for name, grid in (
    ("same", GRID), ("flip_rows", GRID[::-1]),
    ("flip_cols", GRID[:, ::-1]), ("flip_both", GRID[::-1, ::-1]),
)]


def dump(path, value):
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load_frames(evidence):
    audit = json.loads((evidence / "audit.json").read_text(encoding="utf-8"))
    matlab = json.loads((evidence / "matlab_center_detection.json").read_text(encoding="utf-8"))
    detections = {f"{f['group']}/{f['processed_stem']}": f for f in matlab["frames"]}
    all_frames, exclusions = [], []
    for record in audit["frames"]:
        key = f"{record['group']}/{record['processed_stem']}"
        detection = detections[key]
        if not detection["complete_expected_88"]:
            exclusions.append(dict(key=key, stage="K_and_T", reason="LF_center_not_complete_expected_11x8"))
            continue
        if detection["board_size_squares"] != [9, 12]:
            raise ValueError(f"Unexpected MATLAB order: {key}")
        xy = np.asarray(detection["points_matlab_xy_1based"], float) - 1
        if xy.shape != (88, 2) or not np.isfinite(xy).all():
            raise ValueError(key)
        source_xy = xy.copy()
        frame = dict(key=key, group=record["group"], xy=xy,
                     source_xy=source_xy, source_to_canonical_flip_x=None,
                     source_file=record["lf_stack"], candidate_raw_sample=record["candidate_raw_sample"],
                     pairing_status="old/redecoded_SL_gray_identical_ordinal" if record["group"] == "checkboard_pose3" else "ordinal_candidate_within_group",
                     capture_note="没支撑住.txt in raw sample; retained without automatic rejection" if key == "checkboard_pose1/16" else None)
        path = record["sl_measurement_npz_live"]
        if record["sl_detected_corners_retained"] == 88 and path:
            with np.load(path) as z:
                if not np.array_equal(z["pattern_rc"], [8, 11]) or not np.array_equal(z["row_col"], np.indices((8, 11)).reshape(2, -1).T):
                    raise ValueError(f"Unexpected SL grid order: {key}")
                frame.update(sl_xyz=z["xyz_cache_observed"].astype(float),
                             sl_valid=z["valid_bilinear_support"].astype(bool),
                             sl_detector="retained_native_SL_expected_8x11",
                             sl_npz=path, perms=PERMS)
            if frame["sl_valid"].sum() < 6:
                raise ValueError(f"Insufficient finite XYZ support: {key}")
        else:
            exclusions.append(dict(key=key, stage="T_only", reason="SL_not_complete_expected_11x8"))
        all_frames.append(frame)
    return all_frames, exclusions


def source_parity_probes(frames):
    rows = []
    for group in GROUPS:
        own = [f for f in frames if f["group"] == group]
        for index in range(len(own)):
            f = own[index]
            raw_dir = Path("E:/rawdata/20250802") / group / f["candidate_raw_sample"]
            bmps = list(raw_dir.glob("*.bmp"))
            if len(bmps) != 1:
                raise ValueError(f"Expected one source BMP: {f['key']}")
            raw = cv2.imread(str(bmps[0]), cv2.IMREAD_GRAYSCALE)
            small = cv2.resize(raw, SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
            reference = tifffile.imread(f["source_file"], key=4).astype(np.float32)
            reference = cv2.GaussianBlur(reference, (0, 0), 2)
            correlations = {}
            for label, image in (("none", small), ("flip_y", small[::-1]),
                                 ("flip_x", small[:, ::-1]), ("flip_xy", small[::-1, ::-1])):
                blurred = cv2.GaussianBlur(np.ascontiguousarray(image), (0, 0), 2)
                correlations[label] = float(np.corrcoef(blurred[::4, ::4].ravel(), reference[::4, ::4].ravel())[0, 1])
            best = max(correlations, key=correlations.get)
            if best not in ("flip_xy", "flip_y") or correlations[best] < .95:
                raise ValueError(f"Source parity not supported: {f['key']} {correlations}")
            rows.append(dict(key=f["key"], source_bmp=str(bmps[0]), LF_source=f["source_file"], correlations=correlations,
                             best_raw_to_LF_source_flip=best, canonical_additional_flip_x=best=="flip_y"))
    return rows


def fit_extrinsic(frames, board, K, D):
    """Optimize multiple rigid starts and choose by final all-point objective.

    Planar seed ambiguity can make the old single-start helper converge to a
    wrong branch. Keep three seed frames x four rectangular symmetries, plus
    identity; no stored T, test frame, scale, or residual-based trimming.
    """
    starts = [("identity", np.eye(3), np.zeros(3))]
    for index in sorted({0, len(frames) // 2, len(frames) - 1}):
        f = frames[index]
        pose = pnp(board, f["xy"], K, D)
        for label, perm in f["perms"]:
            xyz = f["sl_xyz"][perm] * [1, -1, 1]
            mask = f["sl_valid"][perm] & np.isfinite(xyz).all(1)
            R, t = rigid(xyz[mask], pose["xyz"][mask])
            starts.append((f["key"] + ":" + label, R, t))
    candidates = []
    for seed, R, t in starts:
        previous = None
        try:
            for _ in range(8):
                obs = [orientations(f, R, t, K, D) for f in frames]
                assignment = tuple(o["index"] for o in obs)
                obj = np.ascontiguousarray(np.concatenate([o["xyz"][o["mask"]] for o in obs]), dtype=float)
                img = np.ascontiguousarray(np.concatenate([f["xy"][o["mask"]] for f, o in zip(frames, obs)]), dtype=float)
                ok, r, tv = cv2.solvePnP(obj, img, K, D, cv2.Rodrigues(R)[0], t.reshape(3, 1).copy(), True,
                                         flags=cv2.SOLVEPNP_ITERATIVE)
                if not ok:
                    raise RuntimeError("Rigid optimization failed")
                r, tv = cv2.solvePnPRefineLM(obj, img, K, D, r, tv)
                R, t = cv2.Rodrigues(r)[0], tv.ravel()
                if assignment == previous:
                    break
                previous = assignment
            obs = [orientations(f, R, t, K, D) for f in frames]
            obj = np.concatenate([o["xyz"][o["mask"]] for o in obs])
            img = np.concatenate([f["xy"][o["mask"]] for f, o in zip(frames, obs)])
            if np.any((obj @ R.T + t)[:, 2] <= 0):
                continue
            residual = project(obj, R, t, K, D) - img
            rms = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
            candidates.append((rms, R, t, seed, obs, len(obj)))
        except (RuntimeError, cv2.error, ValueError):
            continue
    if not candidates:
        raise RuntimeError("All rigid starts failed")
    rms, R, t, seed, obs, count = min(candidates, key=lambda x: x[0])
    return R, t, dict(points=count, rms_px=rms, selected_start=seed, attempted_starts=len(starts),
                     converged_starts=len(candidates), fit="six rigid DOF, all finite training corners, no scale/trimming",
                     orientation_by_training_key={f["key"]: o["label"] for f, o in zip(frames, obs)})


def frame_reprojection(frame, K, D, R, t):
    assignment = orientations(frame, R, t, K, D)
    mask = assignment["mask"]
    residual = project(assignment["xyz"][mask], R, t, K, D) - frame["xy"][mask]
    return dict(key=frame["key"], points=int(mask.sum()),
                rms_px=float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1)))),
                median_px=float(np.median(np.linalg.norm(residual, axis=1))),
                orientation=assignment["label"], alternative_orientation_rms_px=assignment["second_rms"])


def aggregate(rows):
    return dict(frames=len(rows), frame_median_rms_px=float(np.median([r["rms_px"] for r in rows])),
                frame_mean_rms_px=float(np.mean([r["rms_px"] for r in rows])),
                frame_p95_rms_px=float(np.percentile([r["rms_px"] for r in rows], 95)))


def pose_rows(frames, K, D):
    return [dict(key=f["key"], rms_px=pnp(BOARD, f["xy"], K, D)["rms"]) for f in frames]


def transform(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def rotation_distance(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra @ Rb.T) - 1) / 2, -1, 1))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("docs/calibration/evidence/20261112_20250802_checkerboard_audit"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    canonical = Path("D:/BBNC/Dataset/20250802/lf/calibration/iniCamPose.mat")
    before_hash = hashlib.sha256(canonical.read_bytes()).hexdigest()
    frames, exclusions = load_frames(args.evidence)
    parity_probes = source_parity_probes(frames)
    parity_by_key = {p["key"]: p for p in parity_probes}
    for f in frames:
        f["source_to_canonical_flip_x"] = parity_by_key[f["key"]]["canonical_additional_flip_x"]
        f["xy"] = f["source_xy"].copy()
        if f["source_to_canonical_flip_x"]:
            f["xy"][:, 0] = SIZE[0] - 1 - f["xy"][:, 0]
    paired = [f for f in frames if "sl_xyz" in f]
    assert len(frames) == 69 and len(paired) == 63
    fifty_frames = [f for f in frames if f["group"] in FIFTY_GROUPS]
    common_K, common_D, common_rms = calibrate(fifty_frames, BOARD, SIZE, "radial2")
    result = dict(
        operation="Independent per-group radial2 K/D and rigid pixel-objective T; leave-one-frame-out checks and cross-group K/T diagnostics",
        coordinate_convention="LF xy and K are OpenCV zero-based, normalized per frame to pose3 image parity using BMP/source-stack correlation. Where recorded, x_canonical=1034-x_source and K principal point follows this map. T maps [Xcache,-Ycache,Zcache] mm to canonical LF camera mm; no scale or extra SL reflection.",
        board_convention="88 corners, x-major/y-fast; 40 mm nominal from retained pose3 board. K does not depend on a common board scale; other groups' metric PnP is conditional on this same nominal. T uses native SL XYZ, no SL scale fitting.",
        intrinsic_model="fx,fy,cx,cy,k1,k2 free; zero skew/tangential/k3; cv2.calibrateCamera, same model family as production MATLAB",
        physical_focal_boundary="Direct output is pixels in 1035x775 LF subview. f_px*9*3.2um is only conditional effective image distance; 0802 exact MLA pitch, resize and physical lens identity unverified.",
        nominal_lens_candidates_mm_from_user=[35, 50, 105],
        common_K_scope="50mm candidate groups1/2/3/6 only; group7 35mm uses its own K/D. Cross-T fixes target family K/D and target-group corner identities.",
        raw_to_LF_source_parity_probes=parity_probes,
        exclusions=exclusions, common_K=common_K, common_D=common_D, common_intrinsic_rms_px=common_rms,
        groups=[], cross_K={}, cross_T_common_K={}, transform_differences_common_K=[],
        roster=[{k: f.get(k) for k in ("key", "group", "source_file", "candidate_raw_sample", "pairing_status", "sl_npz", "capture_note")} for f in frames],
        cv_boundary="LOO K/T excludes the test frame from both fitted K and T; test PnP pose is allowed. Cross-T fixes pooled50 K/D for groups1/2/3/6, and own35 K/D for group7, so it is a consistency diagnostic, not held-out K accuracy.",
    )
    models = {}
    csv_rows = []
    for group in GROUPS:
        own = [f for f in frames if f["group"] == group]
        own_pairs = [f for f in paired if f["group"] == group]
        K, D, rms = calibrate(own, BOARD, SIZE, "radial2")
        R, t, t_info = fit_extrinsic(own_pairs, BOARD, K, D)
        Kc, Dc = (common_K, common_D) if group in FIFTY_GROUPS else (K, D)
        Rc, tc, tc_info = fit_extrinsic(own_pairs, BOARD, Kc, Dc)
        own_pose = pose_rows(own, K, D)
        own_sl = [frame_reprojection(f, K, D, R, t) for f in own_pairs]
        loo, loo_models = [], []
        for heldout in own:
            train = [f for f in own if f["key"] != heldout["key"]]
            Kl, Dl, _ = calibrate(train, BOARD, SIZE, "radial2")
            row = dict(key=heldout["key"], fx_px=Kl[0, 0], fy_px=Kl[1, 1],
                       pnp_reprojection_rms_px=pnp(BOARD, heldout["xy"], Kl, Dl)["rms"])
            if "sl_xyz" in heldout:
                train_pairs = [f for f in own_pairs if f["key"] != heldout["key"]]
                Rl, tl, _ = fit_extrinsic(train_pairs, BOARD, Kl, Dl)
                row["SL_LF_heldout"] = frame_reprojection(heldout, Kl, Dl, Rl, tl)
                loo_models.append(dict(heldout=heldout["key"], K=Kl, D=Dl, T=transform(Rl, tl)))
            loo.append(row)
        fxs, fys = np.array([[x["fx_px"], x["fy_px"]] for x in loo]).T
        entry = dict(group=group, LF_frames=len(own), SL_pair_candidates=len(own_pairs), K=K, D=D,
                     assigned_nominal_lens_mm=50 if group in FIFTY_GROUPS else 35,
                     lens_assignment_basis="Measured pixel focal class and user's {35,50,105}mm candidate set; exact extraction pitch/resize not independently bound",
                     image_domain="canonical pose3 parity", source_to_canonical_flip_x_by_frame={f["key"]:f["source_to_canonical_flip_x"] for f in own},
                     focal_xy_px=[K[0, 0], K[1, 1]], principal_xy_zero_based=K[:2, 2],
                     conditional_effective_image_distance_mm=(K[0, 0] + K[1, 1]) / 2 * .0288,
                     training_intrinsic_rms_px=rms,
                     training_frame_PnP=own_pose, training_SL_LF=own_sl,
                     training_SL_LF_summary=aggregate(own_sl), T=transform(R, t), T_info=t_info,
                     T_with_common_K=transform(Rc, tc), T_with_common_K_info=tc_info,
                     comparison_K=Kc, comparison_D=Dc,
                     loo_focal_x_range_px=[fxs.min(), fxs.max()], loo_focal_y_range_px=[fys.min(), fys.max()],
                     loo_PnP_frame_median_rms_px=float(np.median([r["pnp_reprojection_rms_px"] for r in loo])),
                     loo_SL_LF_summary=aggregate([r["SL_LF_heldout"] for r in loo if "SL_LF_heldout" in r]),
                     loo=loo, loo_models=loo_models)
        result["groups"].append(entry)
        models[group] = dict(K=K, D=D, R=R, t=t, Rc=Rc, tc=tc, Kc=Kc, Dc=Dc)
        Kmat = K.copy()
        Kmat[0, 2] += 1
        Kmat[1, 2] += 1
        Ksource = np.repeat(K[None], len(own), axis=0)
        flips = np.array([f["source_to_canonical_flip_x"] for f in own])
        Ksource[flips, 0, 2] = SIZE[0] - 1 - Ksource[flips, 0, 2]
        np.savez_compressed(output / f"{group}_calibration.npz", K_opencv_zero_based=K,
                            K_matlab_one_based=Kmat, D=D, T_cache_Yflipped_to_LF_mm=transform(R, t),
                            K_source_image_zero_based_per_frame=Ksource, source_frame_keys=np.array([f["key"] for f in own]),
                            source_to_canonical_flip_x=flips,
                            comparison_K_opencv_zero_based=Kc, T_with_comparison_K=transform(Rc, tc))
        for row in own_sl:
            csv_rows.append(dict(group=group, key=row["key"], LF_PnP_rms_px=next(p["rms_px"] for p in own_pose if p["key"] == row["key"]),
                                 SL_LF_rms_px=row["rms_px"], points=row["points"], orientation=row["orientation"]))
        dump(output / f"{group}_summary.json", entry)
        print(json.dumps(clean({k: entry[k] for k in ("group", "LF_frames", "SL_pair_candidates", "focal_xy_px", "training_intrinsic_rms_px", "loo_focal_x_range_px", "loo_SL_LF_summary")}), ensure_ascii=False), flush=True)
    for source in GROUPS:
        model = models[source]
        result["cross_K"][source], result["cross_T_common_K"][source] = {}, {}
        for target in GROUPS:
            target_frames = [f for f in frames if f["group"] == target]
            target_pairs = [f for f in paired if f["group"] == target]
            # Freeze each target frame's physical corner identities using that
            # target group's own T, then score every source T on identical data.
            target_model = models[target]
            frozen_pairs = []
            for f in target_pairs:
                label = orientations(f, target_model["Rc"], target_model["tc"], target_model["Kc"], target_model["Dc"])["label"]
                frozen_pairs.append(dict(f, perms=[p for p in f["perms"] if p[0] == label]))
            result["cross_K"][source][target] = aggregate(pose_rows(target_frames, model["K"], model["D"]))
            result["cross_T_common_K"][source][target] = aggregate([
                frame_reprojection(f, target_model["Kc"], target_model["Dc"], model["Rc"], model["tc"]) for f in frozen_pairs])
    for i, a in enumerate(GROUPS):
        for b in GROUPS[i + 1:]:
            ma, mb = models[a], models[b]
            ca, cb = -ma["Rc"].T @ ma["tc"], -mb["Rc"].T @ mb["tc"]
            result["transform_differences_common_K"].append(dict(
                a=a, b=b, rotation_deg=rotation_distance(ma["Rc"], mb["Rc"]),
                translation_vector_distance_mm=float(np.linalg.norm(ma["tc"] - mb["tc"])),
                LF_center_in_SL_distance_mm=float(np.linalg.norm(ca - cb))))
    Rall, tall, infoall = fit_extrinsic([f for f in paired if f["group"] in FIFTY_GROUPS], BOARD, common_K, common_D)
    pooled_frozen = {}
    for g in GROUPS:
        pooled_frozen[g] = []
        for f in paired:
            if f["group"] == g:
                label = orientations(f, models[g]["Rc"], models[g]["tc"], models[g]["Kc"], models[g]["Dc"])["label"]
                pooled_frozen[g].append(dict(f, perms=[p for p in f["perms"] if p[0] == label]))
    result["pooled_common_K_common_T"] = dict(scope="Fit to 50mm groups only; project group7 using its 35mm K/D as a transfer diagnostic", K=common_K, D=common_D, T=transform(Rall, tall), info=infoall,
        groups={g: aggregate([frame_reprojection(f, models[g]["Kc"], models[g]["Dc"], Rall, tall) for f in pooled_frozen[g]]) for g in GROUPS})
    result["canonical_calibration_sha256_before"] = before_hash
    result["canonical_calibration_sha256_after"] = hashlib.sha256(canonical.read_bytes()).hexdigest()
    assert result["canonical_calibration_sha256_after"] == before_hash
    for model in models.values():
        for R in (model["R"], model["Rc"]):
            assert np.linalg.norm(R.T @ R - np.eye(3)) < 1e-8 and abs(np.linalg.det(R) - 1) < 1e-8
    result["verification"] = "Canonical MAT SHA256 unchanged; all rigid rotations orthonormal with det +1; 69 LF/63 SL frame identities retained; no manual residual-based exclusions"
    dump(output / "comparison.json", result)
    with (output / "per_frame_fit.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
    names = [g.replace("checkboard_", "") for g in GROUPS]
    x = np.arange(5)
    axes[0].plot(x, [g["K"][0, 0] for g in result["groups"]], "o-", label="fx")
    axes[0].plot(x, [g["K"][1, 1] for g in result["groups"]], "s-", label="fy")
    axes[0].set_xticks(x, names)
    axes[0].set_ylabel("Focal length (subview pixels)")
    axes[0].set_title("Independent checkerboard fits")
    axes[0].legend()
    for ax, matrix, title in (
        (axes[1], result["cross_K"], "K transfer: test PnP reprojection"),
        (axes[2], result["cross_T_common_K"], "T transfer: fixed target-family K/D"),
    ):
        values = np.array([[matrix[a][b]["frame_median_rms_px"] for b in GROUPS] for a in GROUPS])
        im = ax.imshow(np.log10(np.maximum(values, .01)), cmap="YlOrRd")
        for y in range(5):
            for col in range(5):
                ax.text(col, y, f"{values[y, col]:.2f}", ha="center", va="center", fontsize=9)
        ax.set_xticks(x, names)
        ax.set_yticks(x, names)
        ax.set_xlabel("Target group")
        ax.set_ylabel("Source group")
        ax.set_title(title + "\nmedian frame RMS (px)")
        fig.colorbar(im, ax=ax, label="log10 RMS (px)", shrink=.75)
    fig.savefig(output / "K_T_comparison.png", dpi=170)
    plt.close(fig)
    print(json.dumps(clean(dict(status="COMPLETE", output=str(output), common_K=common_K,
                               T_differences=result["transform_differences_common_K"])), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
