"""One-click field zero-point anchor calibration for MARS-6500 9x9 Board 1 ranging.

Designed for the repeatable field workflow (e.g. anchor at 95 m, then walk backward 97.5 -> 100 x5 -> 102.5 -> 105 m):
  1. Opens an isolated server-side Viewer anchor session (/api/anchor/begin -> capturing -> /api/anchor/seal ->
     cleanup_and_reload -> /api/anchor/end) so formal UI shots cannot slip in before hot-reload and late/stalled
     anchor requests cannot commit into the formal session after sealing.
  2. Rejects duplicate station IDs, LiDAR occlusion, ROI saturation, degraded LF gate, missing/low temporal clean-frame
     retention, missing/high LiDAR plane RMS, mixed/invalid reference sources, off-center target, exposure/asset
     path or content-SHA256 mismatches, moved target distance (including LiDAR motion checks under --manual-ref-m),
     pre-MAD sensor temperature drift, and insufficient joint inliers after MAD trimming.
  3. Enforces strict multi-shot stability gates (std_mpx, ptp_mpx, max zero-point jump against wrong TEC / bumped focus)
     and strict single-branch positive-slope monotonicity over [0.80, 1.25] * z_anchor for quad_invz models.
  4. Computes exact zero-point shifts for linear_invz, quad_invz, and multi-estimator blend models, applies full
     dispersion/monotonicity gates to optional sub-models, renames stale lodo_* metrics to base_lodo_*, binds exact
     optical assets (path + content SHA256, or explicit fallback mode without leaking base asset paths), self-verifies
     active & per-component residuals, and atomically writes a new frozen calib JSON without overwriting any base,
     input, report, or Viewer session index file.
  5. Safely undoes ONLY anchor shots matching this run's capture_uuid via Viewer's lock-held (expected_id,
     expected_capture_uuid, anchor_token) guard, blocks hot-reload on any incomplete cleanup, reloads with
     (expected_sha256, expected_records_count, anchor_token), and reconciles via Viewer's queryable reload_state.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import math
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Callable, Sequence

import numpy as np

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent.parent
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import b1_9x9_core as core  # noqa: E402

_RESERVED_SESSION_FILENAMES = frozenset({
    "records.json",
    "measurements.csv",
    "capture_note.txt",
    "meta.json",
})


def _norm_resolved_path(path: pathlib.Path) -> str:
    return os.path.normcase(str(pathlib.Path(path).resolve()))


def _is_within_dir(child: pathlib.Path, parent: pathlib.Path) -> bool:
    c_str = _norm_resolved_path(child)
    p_str = _norm_resolved_path(parent)
    if c_str == p_str:
        return True
    p_pref = p_str if p_str.endswith(os.sep) else (p_str + os.sep)
    return c_str.startswith(p_pref)


def _validate_distinct_paths(
    *,
    base_p: pathlib.Path,
    out_p: pathlib.Path,
    rep_p: pathlib.Path | None = None,
    input_paths: Sequence[pathlib.Path] = (),
    protected_dirs: Sequence[pathlib.Path] = (),
) -> None:
    """Reject any path collision, directory target, protected capture subtree, or session-index filename."""
    base_r = pathlib.Path(base_p).resolve()
    out_r = pathlib.Path(out_p).resolve()
    rep_r = pathlib.Path(rep_p).resolve() if rep_p is not None else None

    if out_r.exists() and out_r.is_dir():
        raise ValueError(f"out_calib_path points to an existing directory: {out_r}")
    if rep_r is not None and rep_r.exists() and rep_r.is_dir():
        raise ValueError(f"report_path points to an existing directory: {rep_r}")

    if out_r.name.lower() in _RESERVED_SESSION_FILENAMES:
        raise ValueError(f"out_calib_path must not target reserved Viewer session file: {out_r.name}")
    if rep_r is not None and rep_r.name.lower() in _RESERVED_SESSION_FILENAMES:
        raise ValueError(f"report_path must not target reserved Viewer session file: {rep_r.name}")

    n_base = _norm_resolved_path(base_r)
    n_out = _norm_resolved_path(out_r)
    if n_out == n_base:
        raise ValueError("out_calib_path must not overwrite base_calib_path in place")

    if rep_r is not None:
        n_rep = _norm_resolved_path(rep_r)
        if n_rep == n_base:
            raise ValueError("report_path must not overwrite base_calib_path")
        if n_rep == n_out:
            raise ValueError("report_path must not collide with out_calib_path")
    else:
        n_rep = None

    for inp in input_paths:
        n_inp = _norm_resolved_path(inp)
        if n_out == n_inp:
            raise ValueError(f"out_calib_path must not overwrite protected/input path: {inp}")
        if n_rep is not None and n_rep == n_inp:
            raise ValueError(f"report_path must not overwrite protected/input path: {inp}")

    for pdir in protected_dirs:
        if _is_within_dir(out_r, pdir):
            raise ValueError(f"out_calib_path must not lie inside protected capture directory: {pdir}")
        if rep_r is not None and _is_within_dir(rep_r, pdir):
            raise ValueError(f"report_path must not lie inside protected capture directory: {pdir}")


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _atomic_write_json(path: pathlib.Path, obj: Any) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _required_component_estimators(calib: dict[str, Any]) -> list[str]:
    est_name = str(calib.get("estimator") or "").strip()
    if not est_name:
        raise ValueError("Calibration JSON missing 'estimator' field")
    if est_name in ("blend_esf_jf49", "blend_fftbp_jf49") or calib.get("blend_components"):
        default_comps = ["D_fft_bp_45v", "D_jf49"] if est_name == "blend_fftbp_jf49" else ["D_jf49", "D_esf_fixed"]
        comps = [str(c) for c in (calib.get("blend_components") or default_comps)]
        if not comps:
            raise ValueError("Blend calibration has empty blend_components")
        return comps
    return [est_name]


def _get_submodel(calib: dict[str, Any], est_name: str, is_blend: bool) -> dict[str, Any]:
    if is_blend:
        fits = calib.get("all_estimators_lodo")
        if not isinstance(fits, dict) or not isinstance(fits.get(est_name), dict):
            raise ValueError(f"Blend component {est_name!r} missing from all_estimators_lodo")
        return fits[est_name]
    return calib


def _d_corr_for_model(model: dict[str, Any], d_raw: float, cx_px: float) -> float:
    ku = core._opt_finite_float(model, "k_u_per_px", 0.0)
    ku2 = core._opt_finite_float(model, "k_u2_per_px2", 0.0)
    u0 = core._opt_finite_float(model, "u0_px", 517.5)
    du = float(cx_px) - u0
    return float(d_raw) - (ku * du + ku2 * du * du)


def _expected_d_corr(model: dict[str, Any], z_ref_m: float, d_obs_corr: float) -> float:
    """Invert a single calibration model at z_ref_m to obtain expected horizontal-corrected disparity."""
    if z_ref_m <= 0.5 or not math.isfinite(z_ref_m):
        raise ValueError(f"Invalid z_ref_m={z_ref_m}")
    mt = core.normalize_model_type(model)
    if mt == "pwlin_invz":
        return core.eval_pwlin_invz_d(model, float(z_ref_m))
    if mt == "quad_invz":
        p2 = float(model["p2"])
        p1 = float(model["p1"])
        p0 = float(model["p0"])
        if not (math.isfinite(p2) and math.isfinite(p1) and math.isfinite(p0)):
            raise ValueError("Non-finite quad_invz coefficients")
        target_invz = 1.0 / float(z_ref_m)
        if abs(p2) < 1e-12:
            if p1 <= 1e-6:
                raise ValueError(f"Degenerate or non-positive-slope quad_invz model (p2={p2:.3e}, p1={p1:.3e})")
            return (target_invz - p0) / p1
        c_term = p0 - target_invz
        disc = p1 * p1 - 4.0 * p2 * c_term
        if disc <= 1e-12:
            raise ValueError(f"quad_invz has no strict distinct real root at z={z_ref_m:.3f} m (disc={disc:.3e})")
        sq = math.sqrt(disc)
        r1 = (-p1 + sq) / (2.0 * p2)
        r2 = (-p1 - sq) / (2.0 * p2)
        cands = [r for r in (r1, r2) if (2.0 * p2 * r + p1) > 1e-6]
        if len(cands) != 1:
            raise ValueError(f"quad_invz lacks unique positive-slope root at z={z_ref_m:.3f} m (n_pos={len(cands)})")
        r_pos = float(cands[0])
        r_other = float(r2 if abs(r_pos - r1) < 1e-15 else r1)
        if abs(r_pos - d_obs_corr) >= abs(r_other - d_obs_corr):
            raise ValueError(
                f"quad_invz_wrong_branch_or_ambiguous(d_obs={d_obs_corr:.4f},r_pos={r_pos:.4f},r_other={r_other:.4f})"
            )
        return r_pos
    A = float(model["A_px_m"])
    C = float(model["C_px"])
    if not math.isfinite(A) or not math.isfinite(C) or abs(A) < 1e-6:
        raise ValueError(f"Invalid linear_invz params A_px_m={A}, C_px={C}")
    return A / float(z_ref_m) + C


def _verify_model_monotonic(
    model: dict[str, Any],
    z_anchor_m: float,
    *,
    z_range_m: Sequence[float] | None = None,
) -> tuple[bool, str]:
    """Verify shifted single calibration model stays strictly valid, monotonic, and invertible across operating range."""
    try:
        mt = core.normalize_model_type(model)
        u0 = core._opt_finite_float(model, "u0_px", 517.5)
    except ValueError as exc:
        return False, str(exc)
    if mt == "pwlin_invz":
        try:
            knots, slopes, _c0 = core.validate_pwlin_invz_submodel(model)
        except ValueError as exc:
            return False, str(exc)
        z_pts: list[float] = [float(z_anchor_m) * f for f in (0.80, 0.90, 1.00, 1.10, 1.25)]
        for xk in knots:
            zk = 1.0 / xk
            z_pts.extend([zk * 0.95, zk, zk * 1.05])
        if isinstance(z_range_m, (list, tuple)) and len(z_range_m) == 2:
            try:
                zlo, zhi = float(z_range_m[0]), float(z_range_m[1])
                if math.isfinite(zlo) and math.isfinite(zhi) and 0.5 < zlo < zhi < 500.0:
                    z_pts.extend([zlo, 0.5 * (zlo + zhi), zhi])
            except (TypeError, ValueError):
                pass
        z_grid = sorted({round(min(max(z_v, 1.0), 450.0), 4) for z_v in z_pts if math.isfinite(z_v)})
        if len(z_grid) < 2:
            return False, "pwlin_invz_empty_check_grid"
        d_vals: list[float] = []
        for z_s in z_grid:
            try:
                d_s = core.eval_pwlin_invz_d(model, z_s)
            except Exception as exc:
                return False, f"pwlin_invz_eval_failed(z={z_s:.2f}m:{exc})"
            z_pred, _ = core._predict_single_model(model, d_s, u0)
            if z_pred is None or not math.isfinite(z_pred) or abs(z_pred - z_s) > 1e-3:
                return False, f"pwlin_invz_roundtrip_mismatch(z={z_s:.2f}m,pred={z_pred})"
            d_vals.append(d_s)
        if not all(d_vals[i] > d_vals[i + 1] for i in range(len(d_vals) - 1)):
            return False, "pwlin_invz_nonmonotonic_depth_curve"
        if not all(s > 1e-6 for s in slopes):
            return False, "pwlin_invz_nonpositive_slope"
        return True, ""

    if mt == "linear_invz":
        try:
            core.validate_single_submodel(model)
        except ValueError as exc:
            return False, str(exc)
        A = float(model["A_px_m"])
        C = float(model["C_px"])
        for f in (0.80, 1.00, 1.25):
            z_s = min(max(float(z_anchor_m) * f, 1.0), 450.0)
            d_s = A / z_s + C
            z_pred, _ = core._predict_single_model(model, d_s, u0)
            if z_pred is None or not math.isfinite(z_pred) or abs(z_pred - z_s) > 1e-3:
                return False, f"linear_invz_roundtrip_mismatch(z={z_s:.2f}m,pred={z_pred})"
        return True, ""

    p2 = float(model["p2"])
    p1 = float(model["p1"])
    p0 = float(model["p0"])
    if not (math.isfinite(p2) and math.isfinite(p1) and math.isfinite(p0)):
        return False, "quad_invz_nonfinite_coeffs"
    if abs(p2) < 1e-12:
        return (True, "") if p1 > 1e-6 else (False, f"quad_invz_nonpositive_slope(p1={p1:.3e})")

    z_grid = [float(z_anchor_m) * f for f in (0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.25)]
    d_vals = []
    for z_s in z_grid:
        disc = p1 * p1 - 4.0 * p2 * (p0 - 1.0 / z_s)
        if disc <= 1e-12:
            return False, f"quad_invz_no_real_root_in_range(z={z_s:.2f}m,disc={disc:.3e})"
        sq = math.sqrt(disc)
        r1 = (-p1 + sq) / (2.0 * p2)
        r2 = (-p1 - sq) / (2.0 * p2)
        pos = [r for r in (r1, r2) if (2.0 * p2 * r + p1) > 1e-6]
        if len(pos) != 1:
            return False, f"quad_invz_nonunique_pos_root(z={z_s:.2f}m)"
        d_s = float(pos[0])
        z_pred, _ = core._predict_single_model(model, d_s, u0)
        if z_pred is None or not math.isfinite(z_pred) or abs(z_pred - z_s) > 0.05:
            return False, f"quad_invz_forward_mismatch(z={z_s:.2f}m,pred={z_pred})"
        d_vals.append(d_s)

    if not all(d_vals[i] > d_vals[i + 1] for i in range(len(d_vals) - 1)):
        return False, "quad_invz_nonmonotonic_depth_curve"
    d_vertex = -p1 / (2.0 * p2)
    if (min(d_vals) - 0.05) <= d_vertex <= (max(d_vals) + 0.05):
        return (
            False,
            f"quad_invz_vertex_too_close(dv={d_vertex:.4f},range=[{min(d_vals):.4f},{max(d_vals):.4f}])",
        )
    return True, ""


def _verify_quad_invz_monotonic(model: dict[str, Any], z_anchor_m: float) -> tuple[bool, str]:
    """Backwards-compatible alias forwarding to _verify_model_monotonic."""
    return _verify_model_monotonic(model, z_anchor_m)


def _rename_stale_lodo_keys(d: dict[str, Any]) -> None:
    """Rename base-calib lodo_* diagnostic keys to base_lodo_* so stale metrics never pose as post-anchor stats."""
    for k in [key for key in list(d.keys()) if isinstance(key, str) and key.startswith("lodo_")]:
        d[f"base_{k}"] = d.pop(k)


def _apply_disparity_shift_to_model(model: dict[str, Any], delta_d_px: float) -> dict[str, Any]:
    """Return a copy of a single calibration model shifted by +delta_d_px in disparity zero-point."""
    out = copy.deepcopy(model)
    dd = float(delta_d_px)
    mt = core.normalize_model_type(out)
    if mt == "pwlin_invz":
        _knots, slopes, c0 = core.validate_pwlin_invz_submodel(out)
        new_c0 = round(c0 + dd, 8)
        out["pw_c0_px"] = new_c0
        out["C_px"] = new_c0
        out["A_px_m"] = round(slopes[0], 6)
    else:
        if "C_px" in out and out["C_px"] is not None:
            out["C_px"] = round(float(out["C_px"]) + dd, 8)
        if mt == "quad_invz" or all(out.get(k) is not None for k in ("p2", "p1", "p0")):
            p2 = float(out["p2"])
            p1 = float(out["p1"])
            p0 = float(out["p0"])
            out["p2"] = round(p2, 10)
            out["p1"] = round(p1 - 2.0 * p2 * dd, 10)
            out["p0"] = round(p0 - p1 * dd + p2 * dd * dd, 10)
    _rename_stale_lodo_keys(out)
    return out


def compute_anchored_calib(
    base_calib: dict[str, Any],
    shots: Sequence[dict[str, Any]],
    *,
    base_calib_path: str = "",
    base_calib_sha256: str = "",
    manual_ref_m: float | None = None,
    min_valid_shots: int = 3,
    min_clean_frac: float = 0.80,
    max_cx_offset_px: float = 30.0,
    max_z_spread_m: float = 0.15,
    max_std_mpx: float = 1.5,
    max_ptp_mpx: float = 3.0,
    max_se_mpx: float | None = None,
    max_jump_mpx: float = 20.0,
    max_temp_span_c: float = 0.5,
    mad_floor_mpx: float = 2.0,
    max_lidar_rms_mm: float = 25.0,
    allow_uniform_white: bool = False,
    allow_dark_fallback: bool = False,
    allow_mixed_ref_source: bool = False,
    allow_exp_change: bool = False,
    verify_asset_paths: bool = True,
    require_temp: bool = False,
    live_assets: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Validate anchor shots, reject disturbed outliers, and produce a zero-point-anchored calib dict."""
    if not isinstance(base_calib, dict):
        return {"ok": False, "reason": "invalid_base_calib", "calib": None, "report": {"fail_reason": "invalid_base_calib"}}
    if isinstance(base_calib.get("zero_anchor"), dict):
        reason = "base_calib_already_anchored"
        return {
            "ok": False,
            "reason": reason,
            "calib": None,
            "report": {
                "estimator": str(base_calib.get("estimator") or "").strip(),
                "n_shots_total": len(shots),
                "fail_reason": reason,
            },
        }
    try:
        core.validate_calib_model(base_calib)
    except ValueError as exc:
        reason = f"invalid_base_calib_model({exc})"
        return {
            "ok": False,
            "reason": reason,
            "calib": None,
            "report": {
                "estimator": str(base_calib.get("estimator") or "").strip(),
                "n_shots_total": len(shots),
                "fail_reason": reason,
            },
        }
    est_name = str(base_calib.get("estimator") or "").strip()
    is_blend = bool(est_name in ("blend_esf_jf49", "blend_fftbp_jf49") or base_calib.get("blend_components"))
    req_ests = _required_component_estimators(base_calib)
    req_models = {e: _get_submodel(base_calib, e, is_blend) for e in req_ests}

    if int(min_valid_shots) < 2:
        raise ValueError(f"min_valid_shots must be >= 2 for dispersion gating, got {min_valid_shots}")
    if max_se_mpx is not None:
        mse_v = float(max_se_mpx)
        if not math.isfinite(mse_v) or mse_v <= 0.0:
            raise ValueError(f"max_se_mpx must be positive finite when set, got {max_se_mpx}")
    if manual_ref_m is not None:
        mval = float(manual_ref_m)
        if not math.isfinite(mval) or mval <= 0.5 or mval > 500.0:
            return {"ok": False, "reason": f"invalid_manual_ref_m({manual_ref_m})", "calib": None, "report": {}}

    # Reject duplicate station IDs and duplicate capture_uuids upfront so repeated records cannot inflate valid counts
    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    seen_uuids: set[str] = set()
    dup_uuids: list[str] = []
    norm_sids: list[str] = []
    for idx, rec in enumerate(shots):
        raw_id = rec.get("id")
        sid = str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else f"shot_{idx + 1:03d}"
        if sid in seen_ids:
            dup_ids.append(sid)
        seen_ids.add(sid)
        norm_sids.append(sid)
        raw_u = rec.get("capture_uuid")
        u_str = str(raw_u).strip() if raw_u is not None and str(raw_u).strip() else ""
        if u_str:
            if u_str in seen_uuids:
                dup_uuids.append(u_str)
            seen_uuids.add(u_str)
    if dup_ids:
        uniq_dups = sorted(set(dup_ids))
        reason = f"duplicate_station_ids({','.join(uniq_dups)})"
        return {
            "ok": False,
            "reason": reason,
            "calib": None,
            "report": {
                "estimator": est_name,
                "required_estimators": req_ests,
                "n_shots_total": len(shots),
                "duplicate_ids": uniq_dups,
                "fail_reason": reason,
            },
        }
    if dup_uuids:
        uniq_udups = sorted(set(dup_uuids))
        reason = f"duplicate_capture_uuids({','.join(uniq_udups)})"
        return {
            "ok": False,
            "reason": reason,
            "calib": None,
            "report": {
                "estimator": est_name,
                "required_estimators": req_ests,
                "n_shots_total": len(shots),
                "duplicate_capture_uuids": uniq_udups,
                "fail_reason": reason,
            },
        }

    base_exp_ms = int(round(float(base_calib["exp_ms"]))) if base_calib.get("exp_ms") is not None else None
    per_shot_audit: list[dict[str, Any]] = []
    valid_candidates: list[dict[str, Any]] = []

    for sid, rec in zip(norm_sids, shots):
        reasons: list[str] = []
        if rec.get("lf_ok") is False or rec.get("ok") is False:
            reasons.append("lf_not_ok")
        lidar = rec.get("lidar") if isinstance(rec.get("lidar"), dict) else {}
        if bool(rec.get("occluded")) or bool(lidar.get("occluded")):
            reasons.append("lidar_occluded")
        if int(rec.get("roi_sat_px") or 0) > 0:
            reasons.append(f"roi_saturated({int(rec.get('roi_sat_px') or 0)})")
        temp = rec.get("temporal") if isinstance(rec.get("temporal"), dict) else {}
        if bool(temp.get("degraded_gate")):
            reasons.append("degraded_gate")
        n_f = int(temp.get("n_frames") or rec.get("n_lf_frames") or 0)
        n_clean = temp.get("n_clean_strict")
        n_clean_checked = False
        if n_f >= 4:
            n_clean_checked = True
            if n_clean is None or not math.isfinite(float(n_clean)):
                reasons.append("missing_n_clean_strict")
            else:
                frac = float(n_clean) / float(n_f)
                if frac < float(min_clean_frac) - 1e-9:
                    reasons.append(f"low_clean_frame_frac({int(n_clean)}/{n_f})")

        ws_rec = str(rec.get("white_src") or "").strip()
        if ws_rec == "uniform_fallback" and not allow_uniform_white:
            reasons.append("uniform_fallback_white")
        ds_rec = str(rec.get("dark_src") or "").strip()
        if ds_rec == "scalar_94.5_fallback" and bool(base_calib.get("dark_path")) and not allow_dark_fallback:
            reasons.append("dark_fallback_mismatch")
        exp_rec = rec.get("exp_ms")
        if exp_rec is not None:
            if not math.isfinite(float(exp_rec)):
                reasons.append("invalid_exp_ms")
            elif (not allow_exp_change) and base_exp_ms is not None and int(round(float(exp_rec))) != base_exp_ms:
                reasons.append(f"exp_ms_mismatch(shot={int(round(float(exp_rec)))},base={base_exp_ms})")

        circ = rec.get("circle") if isinstance(rec.get("circle"), dict) else {}
        cx_raw = circ.get("cx")
        cx_px: float | None = None
        if cx_raw is None or not math.isfinite(float(cx_raw)):
            reasons.append("missing_cx")
        else:
            cx_px = float(cx_raw)
            for e in req_ests:
                u0_ref = core._opt_finite_float(req_models[e], "u0_px", 517.5)
                if abs(cx_px - u0_ref) > float(max_cx_offset_px):
                    reasons.append(f"cx_off_center({e}:{cx_px:.1f}_vs_{u0_ref:.1f})")
                    break

        z_ref: float | None = None
        ref_src = str(rec.get("ref_source") or "").strip()
        lidar_rms_checked = False
        if manual_ref_m is not None:
            z_ref = float(manual_ref_m)
        else:
            zr_raw = rec.get("z_ref_m")
            if zr_raw is None or not math.isfinite(float(zr_raw)) or float(zr_raw) <= 0.5:
                reasons.append("missing_z_ref_m")
            else:
                z_ref = float(zr_raw)
            if ref_src not in ("lidar_apd2", "manual"):
                reasons.append(f"invalid_ref_source({ref_src or 'empty'})")
            elif ref_src == "lidar_apd2":
                lidar_rms_checked = True
                if not bool(lidar.get("ok", False)):
                    reasons.append("lidar_not_ok")
                rms_mm = lidar.get("plane_rms_mm")
                if rms_mm is None or not math.isfinite(float(rms_mm)):
                    reasons.append("missing_lidar_plane_rms")
                elif float(rms_mm) > float(max_lidar_rms_mm):
                    reasons.append(f"high_lidar_rms({float(rms_mm):.1f}mm)")

        disps = rec.get("disparities") if isinstance(rec.get("disparities"), dict) else {}
        deltas_mpx: dict[str, float] = {}
        d_corrs: dict[str, float] = {}
        if cx_px is not None and z_ref is not None:
            for e in req_ests:
                dv = disps.get(e)
                if dv is None or not math.isfinite(float(dv)):
                    reasons.append(f"missing_disp({e})")
                    continue
                try:
                    dc = _d_corr_for_model(req_models[e], float(dv), cx_px)
                    d_exp = _expected_d_corr(req_models[e], z_ref, dc)
                    d_corrs[e] = dc
                    deltas_mpx[e] = (dc - d_exp) * 1000.0
                except Exception as exc:
                    reasons.append(f"invert_err({e}:{exc})")

        entry = {
            "id": sid,
            "ref_source": ref_src or None,
            "z_ref_m": round(z_ref, 4) if z_ref is not None else None,
            "cx_px": round(cx_px, 3) if cx_px is not None else None,
            "sensor_temp_c": rec.get("sensor_temp_c"),
            "n_clean_strict": n_clean,
            "n_frames": n_f,
            "n_clean_strict_checked": n_clean_checked,
            "lidar_rms_checked": lidar_rms_checked,
            "white_src": ws_rec or None,
            "white_sha256": str(rec.get("white_sha256") or "").strip() or None,
            "dark_src": ds_rec or None,
            "dark_sha256": str(rec.get("dark_sha256") or "").strip() or None,
            "exp_ms": int(round(float(exp_rec))) if exp_rec is not None and math.isfinite(float(exp_rec)) else None,
            "deltas_mpx": {k: round(v, 4) for k, v in deltas_mpx.items()},
            "stage1_pass": len(reasons) == 0,
            "reject_reasons": reasons,
        }
        per_shot_audit.append(entry)
        if not reasons:
            valid_candidates.append({
                "id": sid,
                "rec": rec,
                "ref_source": ref_src,
                "n_clean_strict_checked": n_clean_checked,
                "lidar_rms_checked": lidar_rms_checked,
                "z_ref_m": z_ref,
                "cx_px": cx_px,
                "sensor_temp_c": rec.get("sensor_temp_c"),
                "deltas_mpx": deltas_mpx,
                "d_corrs": d_corrs,
            })

    report: dict[str, Any] = {
        "estimator": est_name,
        "required_estimators": req_ests,
        "n_shots_total": len(shots),
        "n_stage1_valid": len(valid_candidates),
        "per_shot": per_shot_audit,
        "kept_ids": [],
        "mad_dropped_ids": [],
        "gates": {},
    }

    if len(valid_candidates) < int(min_valid_shots):
        reason = f"insufficient_clean_shots({len(valid_candidates)}<{int(min_valid_shots)})"
        report["fail_reason"] = reason
        return {"ok": False, "reason": reason, "calib": None, "report": report}

    # Enforce uniform ref_source in non-override mode unless explicitly allowed
    ref_sources = sorted({str(c["ref_source"] or "unknown") for c in valid_candidates})
    if manual_ref_m is None and len(ref_sources) > 1 and not allow_mixed_ref_source:
        reason = f"mixed_ref_source({ref_sources})"
        report["fail_reason"] = reason
        return {"ok": False, "reason": reason, "calib": None, "report": report}

    # Verify optical asset path, content SHA256, & exposure uniformity across ALL stage-1 valid anchor shots
    uniform_assets: dict[str, Any] = {}
    for field in ("white_src", "white_sha256", "dark_src", "dark_sha256", "centers_src", "centers_sha256", "exp_ms"):
        vals_f: list[Any] = []
        for c in valid_candidates:
            v = c["rec"].get(field)
            if field == "exp_ms":
                vals_f.append(int(round(float(v))) if v is not None and math.isfinite(float(v)) else None)
            else:
                s = str(v).strip() if v is not None else ""
                vals_f.append(s if s else None)
        non_none = [v for v in vals_f if v is not None]
        if non_none:
            if len(non_none) != len(vals_f) or len(set(non_none)) > 1:
                reason = f"mixed_{field}({sorted(set(str(v) for v in vals_f))})"
                report["fail_reason"] = reason
                return {"ok": False, "reason": reason, "calib": None, "report": report}
            uniform_assets[field] = non_none[0]
        else:
            uniform_assets[field] = None

    # Verify target remained stationary during anchor sequence (both z_ref_m and LiDAR z_apd2_m if available)
    zs_valid = np.array([float(c["z_ref_m"]) for c in valid_candidates], dtype=np.float64)
    z_spread_m = float(zs_valid.max() - zs_valid.min())
    report["gates"]["z_spread_m"] = round(z_spread_m, 4)
    if z_spread_m > float(max_z_spread_m):
        reason = f"anchor_target_moved(z_spread={z_spread_m:.3f}m>{float(max_z_spread_m):.3f}m)"
        report["fail_reason"] = reason
        return {"ok": False, "reason": reason, "calib": None, "report": report}

    lidar_zs_valid: list[float] = []
    for c in valid_candidates:
        lid = c["rec"].get("lidar")
        if isinstance(lid, dict) and lid.get("ok") is not False:
            za = lid.get("z_apd2_m")
            if za is not None and math.isfinite(float(za)) and float(za) > 0.5:
                lidar_zs_valid.append(float(za))
    lidar_z_spread_m: float | None = None
    if len(lidar_zs_valid) >= 2:
        lidar_z_spread_m = float(max(lidar_zs_valid) - min(lidar_zs_valid))
        report["gates"]["lidar_z_spread_m"] = round(lidar_z_spread_m, 4)
        if lidar_z_spread_m > float(max_z_spread_m):
            reason = f"anchor_target_moved_lidar(lidar_z_spread={lidar_z_spread_m:.3f}m>{float(max_z_spread_m):.3f}m)"
            report["fail_reason"] = reason
            return {"ok": False, "reason": reason, "calib": None, "report": report}
    else:
        report["gates"]["lidar_z_spread_m"] = None

    # Pre-MAD sensor temperature stability gate on ALL stage-1 valid candidates so MAD cannot mask a thermal ramp
    temps_pre = [
        float(c["sensor_temp_c"])
        for c in valid_candidates
        if c["sensor_temp_c"] is not None and math.isfinite(float(c["sensor_temp_c"]))
    ]
    if 0 < len(temps_pre) < len(valid_candidates):
        reason = f"partial_missing_sensor_temp_c({len(temps_pre)}/{len(valid_candidates)})"
        report["fail_reason"] = reason
        return {"ok": False, "reason": reason, "calib": None, "report": report}
    if not temps_pre and require_temp:
        reason = "missing_sensor_temp_c"
        report["fail_reason"] = reason
        return {"ok": False, "reason": reason, "calib": None, "report": report}
    temp_span_pre = round(float(max(temps_pre) - min(temps_pre)), 3) if len(temps_pre) >= 2 else (0.0 if temps_pre else None)
    report["gates"]["sensor_temp_c_span_pre_mad"] = temp_span_pre
    if temp_span_pre is not None and temp_span_pre > float(max_temp_span_c):
        reason = f"sensor_temp_drifting(pre_mad_span={temp_span_pre:.2f}C>{float(max_temp_span_c):.2f}C)"
        report["fail_reason"] = reason
        return {"ok": False, "reason": reason, "calib": None, "report": report}

    # MAD outlier rejection across required estimators: fail if joint inliers fall below min_valid_shots!
    inliers = list(valid_candidates)
    mad_dropped: list[str] = []
    if len(valid_candidates) >= max(4, int(min_valid_shots) + 1):
        keep_mask = np.ones(len(valid_candidates), dtype=bool)
        for e in req_ests:
            vals = np.array([float(c["deltas_mpx"][e]) for c in valid_candidates], dtype=np.float64)
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            thr = max(float(mad_floor_mpx), 3.0 * 1.4826 * mad)
            keep_mask &= (np.abs(vals - med) <= thr)
        inliers = [c for c, ok_m in zip(valid_candidates, keep_mask) if ok_m]
        mad_dropped = [c["id"] for c, ok_m in zip(valid_candidates, keep_mask) if not ok_m]
        report["kept_ids"] = [c["id"] for c in inliers]
        report["mad_dropped_ids"] = mad_dropped
        if len(inliers) < int(min_valid_shots):
            reason = (
                f"insufficient_inliers_after_mad({len(inliers)}<{int(min_valid_shots)},"
                f"dropped={','.join(mad_dropped)})"
            )
            report["fail_reason"] = reason
            return {"ok": False, "reason": reason, "calib": None, "report": report}
    else:
        report["kept_ids"] = [c["id"] for c in inliers]
        report["mad_dropped_ids"] = mad_dropped

    temps_in = [
        float(c["sensor_temp_c"])
        for c in inliers
        if c["sensor_temp_c"] is not None and math.isfinite(float(c["sensor_temp_c"]))
    ]
    temp_mean = round(float(np.mean(temps_in)), 3) if temps_in else None
    temp_span_in = round(float(max(temps_in) - min(temps_in)), 3) if len(temps_in) >= 2 else (0.0 if temps_in else None)
    report["gates"]["sensor_temp_c_mean"] = temp_mean
    report["gates"]["sensor_temp_c_span"] = temp_span_pre
    report["gates"]["sensor_temp_c_span_inliers"] = temp_span_in

    n_valid = len(valid_candidates)
    n_clean_checked_cnt = sum(1 for c in valid_candidates if c["n_clean_strict_checked"])
    lidar_rms_checked_cnt = sum(1 for c in valid_candidates if c["lidar_rms_checked"])
    missing_telemetry: list[str] = []
    if not temps_pre:
        missing_telemetry.append("sensor_temp_c")
    if uniform_assets["white_src"] is None:
        missing_telemetry.append("white_src")
    if uniform_assets["white_sha256"] is None:
        missing_telemetry.append("white_sha256")
    if uniform_assets["dark_src"] is None:
        missing_telemetry.append("dark_src")
    if manual_ref_m is not None and lidar_z_spread_m is None:
        missing_telemetry.append("lidar.z_apd2_m")
    report["gates"]["ref_source_mode"] = "manual_override" if manual_ref_m is not None else ",".join(ref_sources)
    report["gates"]["missing_telemetry"] = missing_telemetry
    report["gates"]["checks_applied"] = {
        "n_valid_shots": n_valid,
        "n_kept_shots": len(inliers),
        "n_clean_strict_checked_shots": n_clean_checked_cnt,
        "n_clean_strict_checked": n_clean_checked_cnt == n_valid,
        "lidar_rms_checked_shots": lidar_rms_checked_cnt,
        "lidar_rms_checked": (lidar_rms_checked_cnt == n_valid) and (n_valid > 0),
        "lidar_z_spread_shots": len(lidar_zs_valid),
        "lidar_z_spread_checked": lidar_z_spread_m is not None,
        "temp_checked_shots": len(temps_pre),
        "temp_span_pre_mad_checked": temp_span_pre is not None,
        "white_src_uniform_checked": uniform_assets["white_src"] is not None,
        "white_sha256_uniform_checked": uniform_assets["white_sha256"] is not None,
        "dark_src_uniform_checked": uniform_assets["dark_src"] is not None,
        "dark_sha256_uniform_checked": uniform_assets["dark_sha256"] is not None,
        "exp_ms_checked": uniform_assets["exp_ms"] is not None and base_exp_ms is not None,
    }

    # Per-estimator dispersion (disturbance / pedestrian wake gate) & max jump gate
    est_stats: dict[str, dict[str, Any]] = {}
    gate_failures: list[str] = []
    use_se_gate = max_se_mpx is not None
    for e in req_ests:
        arr = np.array([float(c["deltas_mpx"][e]) for c in inliers], dtype=np.float64)
        mean_mpx = float(np.mean(arr))
        std_mpx = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
        se_mpx = float(std_mpx / math.sqrt(len(arr))) if len(arr) >= 2 else 0.0
        ptp_mpx = float(arr.max() - arr.min())
        est_stats[e] = {
            "delta_d_mpx": round(mean_mpx, 4),
            "std_mpx": round(std_mpx, 4),
            "se_mpx": round(se_mpx, 4),
            "ptp_mpx": round(ptp_mpx, 4),
            "per_shot_mpx": [round(float(v), 4) for v in arr],
        }
        if use_se_gate:
            if se_mpx > float(max_se_mpx):  # type: ignore[arg-type]
                gate_failures.append(f"{e}:se={se_mpx:.2f}mpx>{float(max_se_mpx):.2f}")
            if std_mpx > float(max_std_mpx):
                gate_failures.append(f"{e}:std={std_mpx:.2f}mpx>{float(max_std_mpx):.2f}")
            if max_ptp_mpx is not None and ptp_mpx > float(max_ptp_mpx):
                gate_failures.append(f"{e}:ptp={ptp_mpx:.2f}mpx>{float(max_ptp_mpx):.2f}")
        else:
            if std_mpx > float(max_std_mpx):
                gate_failures.append(f"{e}:std={std_mpx:.2f}mpx>{float(max_std_mpx):.2f}")
            if ptp_mpx > float(max_ptp_mpx):
                gate_failures.append(f"{e}:ptp={ptp_mpx:.2f}mpx>{float(max_ptp_mpx):.2f}")
        if abs(mean_mpx) > float(max_jump_mpx):
            gate_failures.append(f"{e}:jump={mean_mpx:+.2f}mpx>|{float(max_jump_mpx):.1f}|")

    report["gates"]["convergence_mode"] = "se" if use_se_gate else "std_ptp"
    report["gates"]["max_se_mpx"] = round(float(max_se_mpx), 4) if use_se_gate else None
    report["gates"]["per_estimator"] = est_stats
    if gate_failures:
        reason = "anchor_gate_failed:" + ";".join(gate_failures)
        report["fail_reason"] = reason
        return {"ok": False, "reason": reason, "calib": None, "report": report}

    # Build new frozen calibration dict (update all required + stable optional sub-models; drop stale un-anchored!)
    new_calib = copy.deepcopy(base_calib)
    _rename_stale_lodo_keys(new_calib)
    z_anchor_mean = float(np.mean([float(c["z_ref_m"]) for c in inliers]))
    cx_anchor_mean = float(np.mean([float(c["cx_px"]) for c in inliers]))

    def _anchor_optional_submodels(old_all: dict[str, Any], updated_all: dict[str, Any]) -> None:
        for other_e, sub_m in old_all.items():
            if other_e in updated_all or not isinstance(sub_m, dict):
                continue
            vals_other: list[float] = []
            for c in inliers:
                dv = (c["rec"].get("disparities") or {}).get(other_e)
                if dv is None or not math.isfinite(float(dv)):
                    vals_other = []
                    break
                try:
                    dc_o = _d_corr_for_model(sub_m, float(dv), float(c["cx_px"]))
                    de_o = _expected_d_corr(sub_m, float(c["z_ref_m"]), dc_o)
                    vals_other.append(dc_o - de_o)
                except Exception:
                    vals_other = []
                    break
            if len(vals_other) == len(inliers):
                arr_o = np.asarray(vals_other, dtype=np.float64) * 1000.0
                std_o = float(np.std(arr_o, ddof=1)) if len(arr_o) >= 2 else 0.0
                se_o = float(std_o / math.sqrt(len(arr_o))) if len(arr_o) >= 2 else 0.0
                ptp_o = float(arr_o.max() - arr_o.min())
                mean_o = float(np.mean(arr_o))
                disp_ok = (
                    (se_o <= float(max_se_mpx) and std_o <= float(max_std_mpx) and (max_ptp_mpx is None or ptp_o <= float(max_ptp_mpx)))
                    if use_se_gate
                    else (std_o <= float(max_std_mpx) and ptp_o <= float(max_ptp_mpx))
                )
                if disp_ok and abs(mean_o) <= float(max_jump_mpx):
                    cand_sub = _apply_disparity_shift_to_model(sub_m, float(np.mean(vals_other)))
                    ok_mono_o, _ = _verify_model_monotonic(cand_sub, z_anchor_mean, z_range_m=new_calib.get("z_range_m"))
                    if ok_mono_o:
                        updated_all[other_e] = cand_sub

    if is_blend:
        old_all = new_calib.get("all_estimators_lodo") or {}
        updated_all: dict[str, Any] = {}
        for e in req_ests:
            dd_px = est_stats[e]["delta_d_mpx"] * 1e-3
            shifted_e = _apply_disparity_shift_to_model(old_all[e], dd_px)
            ok_m, err_m = _verify_model_monotonic(shifted_e, z_anchor_mean, z_range_m=new_calib.get("z_range_m"))
            if not ok_m:
                reason = f"shifted_model_invalid({e}:{err_m})"
                report["fail_reason"] = reason
                return {"ok": False, "reason": reason, "calib": None, "report": report}
            updated_all[e] = shifted_e
        _anchor_optional_submodels(old_all, updated_all)
        new_calib["all_estimators_lodo"] = updated_all
        primary = req_ests[0]
        for k in ("A_px_m", "C_px", "p2", "p1", "p0", "pw_knots_invz", "pw_knots_z_m", "pw_slopes_px_m", "pw_c0_px"):
            if k in updated_all[primary]:
                new_calib[k] = updated_all[primary][k]
    else:
        e0 = req_ests[0]
        dd0 = est_stats[e0]["delta_d_mpx"] * 1e-3
        shifted = _apply_disparity_shift_to_model(new_calib, dd0)
        ok_m, err_m = _verify_model_monotonic(shifted, z_anchor_mean, z_range_m=new_calib.get("z_range_m"))
        if not ok_m:
            reason = f"shifted_model_invalid({e0}:{err_m})"
            report["fail_reason"] = reason
            return {"ok": False, "reason": reason, "calib": None, "report": report}
        new_calib.update(shifted)
        if isinstance(new_calib.get("all_estimators_lodo"), dict):
            old_all = new_calib["all_estimators_lodo"]
            updated_all = {}
            if e0 in old_all and isinstance(old_all[e0], dict):
                updated_all[e0] = _apply_disparity_shift_to_model(old_all[e0], dd0)
            _anchor_optional_submodels(old_all, updated_all)
            new_calib["all_estimators_lodo"] = updated_all

    # Bind exact optical assets (path + content SHA256); never leak base white/dark paths into fallback mode!
    live_white_hint = str(live_assets.get("white_src") or "").strip() if live_assets else ""
    eff_white = uniform_assets["white_src"] or live_white_hint
    eff_white_sha = uniform_assets["white_sha256"] or (
        str(live_assets.get("white_sha256") or "").strip() if live_assets and (uniform_assets["white_src"] in (None, live_white_hint)) else ""
    )
    live_centers_ok = bool(live_assets) and (uniform_assets["white_src"] in (None, live_white_hint))
    eff_centers = uniform_assets["centers_src"] or (
        str(live_assets.get("centers_path") or "").strip() if live_centers_ok else ""
    )
    eff_centers_sha = uniform_assets["centers_sha256"] or (
        str(live_assets.get("centers_sha256") or "").strip() if live_centers_ok else ""
    )
    live_dark_hint = str(live_assets.get("dark_src") or "").strip() if live_assets else ""
    eff_dark = uniform_assets["dark_src"] or live_dark_hint
    eff_dark_sha = uniform_assets["dark_sha256"] or (
        str(live_assets.get("dark_sha256") or "").strip() if live_assets and (uniform_assets["dark_src"] in (None, live_dark_hint)) else ""
    )
    base_white_str = str(base_calib.get("white_path") or "").strip()

    if eff_white == "uniform_fallback":
        new_calib.pop("white_path", None)
        new_calib.pop("white_sha256", None)
        new_calib["white_mode"] = "uniform_fallback"
        if eff_centers:
            new_calib["centers_path"] = eff_centers
        if eff_centers_sha:
            new_calib["centers_sha256"] = eff_centers_sha
    elif eff_white:
        new_calib.pop("white_mode", None)
        new_calib["white_path"] = eff_white
        if eff_white_sha and eff_white_sha != "uniform_fallback":
            new_calib["white_sha256"] = eff_white_sha
        if eff_centers:
            new_calib["centers_path"] = eff_centers
        elif eff_white != base_white_str:
            sib_centers = pathlib.Path(eff_white).parent / "mla_centers_refined.npy"
            if sib_centers.is_file():
                new_calib["centers_path"] = str(sib_centers)
            else:
                reason = f"missing_paired_centers_for_new_white({eff_white})"
                report["fail_reason"] = reason
                return {"ok": False, "reason": reason, "calib": None, "report": report}
        if eff_centers_sha:
            new_calib["centers_sha256"] = eff_centers_sha
    else:
        if eff_centers:
            new_calib["centers_path"] = eff_centers
        if eff_centers_sha:
            new_calib["centers_sha256"] = eff_centers_sha

    if eff_dark == "scalar_94.5_fallback":
        new_calib.pop("dark_path", None)
        new_calib.pop("dark_sha256", None)
        new_calib["dark_mode"] = "scalar_94.5_fallback"
    elif eff_dark:
        new_calib.pop("dark_mode", None)
        new_calib["dark_path"] = eff_dark
        if eff_dark_sha and not eff_dark_sha.startswith("scalar:"):
            new_calib["dark_sha256"] = eff_dark_sha

    if uniform_assets["exp_ms"] is not None:
        new_calib["exp_ms"] = int(uniform_assets["exp_ms"])

    # Verify referenced asset files actually exist on disk unless cross-machine opt-out was requested
    if verify_asset_paths:
        wp_out = new_calib.get("white_path")
        if wp_out and not pathlib.Path(str(wp_out)).is_file():
            reason = f"missing_white_path_file({wp_out})"
            report["fail_reason"] = reason
            return {"ok": False, "reason": reason, "calib": None, "report": report}
        cp_out = new_calib.get("centers_path")
        if cp_out and not pathlib.Path(str(cp_out)).is_file():
            reason = f"missing_centers_path_file({cp_out})"
            report["fail_reason"] = reason
            return {"ok": False, "reason": reason, "calib": None, "report": report}
        dp_out = new_calib.get("dark_path")
        if dp_out and not pathlib.Path(str(dp_out)).exists():
            reason = f"missing_dark_path_file({dp_out})"
            report["fail_reason"] = reason
            return {"ok": False, "reason": reason, "calib": None, "report": report}

    report["assets"] = {
        "white_path": new_calib.get("white_path"),
        "white_mode": new_calib.get("white_mode"),
        "white_sha256": new_calib.get("white_sha256"),
        "centers_path": new_calib.get("centers_path"),
        "centers_sha256": new_calib.get("centers_sha256"),
        "dark_path": new_calib.get("dark_path"),
        "dark_mode": new_calib.get("dark_mode"),
        "dark_sha256": new_calib.get("dark_sha256"),
        "exp_ms": new_calib.get("exp_ms"),
    }

    # Self-verify anchored model (overall AND per required component) against all kept anchor shots
    verify_errs_m: list[float] = []
    for c in inliers:
        z_hat, _ = core.predict_depth_m(new_calib, c["rec"].get("disparities") or {}, float(c["cx_px"]))
        if z_hat is None or not math.isfinite(z_hat):
            reason = f"self_verify_predict_none({c['id']})"
            report["fail_reason"] = reason
            return {"ok": False, "reason": reason, "calib": None, "report": report}
        verify_errs_m.append(float(z_hat) - float(c["z_ref_m"]))
    mean_ver_err = float(np.mean(verify_errs_m))
    max_abs_ver_err = float(np.max(np.abs(verify_errs_m)))
    if abs(mean_ver_err) > 0.05:
        reason = f"self_verify_residual_too_large(mean={mean_ver_err:+.4f}m,max_abs={max_abs_ver_err:.4f}m)"
        report["fail_reason"] = reason
        return {"ok": False, "reason": reason, "calib": None, "report": report}

    comp_verify: dict[str, dict[str, Any]] = {}
    for e in req_ests:
        sub_new = _get_submodel(new_calib, e, is_blend)
        c_errs: list[float] = []
        for c in inliers:
            dv = float((c["rec"].get("disparities") or {})[e])
            z_e, _ = core._predict_single_model(sub_new, dv, float(c["cx_px"]))
            if z_e is None or not math.isfinite(z_e):
                reason = f"self_verify_component_predict_none({e},{c['id']})"
                report["fail_reason"] = reason
                return {"ok": False, "reason": reason, "calib": None, "report": report}
            c_errs.append(float(z_e) - float(c["z_ref_m"]))
        c_mean = float(np.mean(c_errs))
        c_max = float(np.max(np.abs(c_errs)))
        comp_verify[e] = {
            "mean_err_m": round(c_mean, 5),
            "max_abs_err_m": round(c_max, 4),
            "errs_m": [round(v, 4) for v in c_errs],
        }
        if abs(c_mean) > 0.05:
            reason = f"self_verify_component_residual_too_large({e}:mean={c_mean:+.4f}m,max_abs={c_max:.4f}m)"
            report["fail_reason"] = reason
            return {"ok": False, "reason": reason, "calib": None, "report": report}

    anchored_at = datetime.datetime.now().isoformat(timespec="seconds")
    new_calib["created_at"] = anchored_at
    new_calib["zero_anchor"] = {
        "anchored_at": anchored_at,
        "base_calib_path": str(base_calib_path),
        "base_calib_sha256": str(base_calib_sha256),
        "z_anchor_mean_m": round(z_anchor_mean, 4),
        "z_anchor_spread_m": round(z_spread_m, 4),
        "lidar_z_anchor_spread_m": round(lidar_z_spread_m, 4) if lidar_z_spread_m is not None else None,
        "cx_anchor_mean_px": round(cx_anchor_mean, 2),
        "sensor_temp_c_mean": temp_mean,
        "sensor_temp_c_span": temp_span_pre,
        "n_shots_total": len(shots),
        "n_shots_kept": len(inliers),
        "kept_ids": report["kept_ids"],
        "mad_dropped_ids": mad_dropped,
        "convergence_mode": report["gates"]["convergence_mode"],
        "max_se_mpx": report["gates"]["max_se_mpx"],
        "per_estimator": est_stats,
        "self_verify_mean_err_m": round(mean_ver_err, 5),
        "self_verify_max_abs_err_m": round(max_abs_ver_err, 4),
        "self_verify_per_estimator": comp_verify,
        "assets": report["assets"],
    }
    report["self_verify_errs_m"] = [round(v, 4) for v in verify_errs_m]
    report["self_verify_mean_err_m"] = round(mean_ver_err, 5)
    report["self_verify_max_abs_err_m"] = round(max_abs_ver_err, 4)
    report["self_verify_per_estimator"] = comp_verify
    report["z_anchor_mean_m"] = round(z_anchor_mean, 4)
    return {"ok": True, "reason": "", "calib": new_calib, "report": report}


def _http_get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 45.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            obj = json.loads(body)
        except Exception:
            obj = {"ok": False, "error": body or str(exc)}
        return int(exc.code), obj


def _poll_sleep(sleep_fn: Callable[[float], None], dt_s: float) -> None:
    t0 = time.monotonic()
    sleep_fn(dt_s)
    if time.monotonic() - t0 < 0.005:
        time.sleep(min(0.02, dt_s))


def _wait_viewer_idle(
    viewer_url: str,
    sent_uuids: set[str],
    timeout_s: float = 25.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[bool, dict[str, Any] | None, str]:
    """Wait until Viewer finishes active capture and background disk archival."""
    deadline = time.monotonic() + float(timeout_s)
    last_st: dict[str, Any] | None = None
    last_err = ""
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            return False, last_st, last_err or "viewer_idle_wait_timeout"
        try:
            st = _http_get_json(f"{viewer_url}/api/status", timeout=min(8.0, max(0.01, rem)))
            last_st = st
            pend_recs = st.get("pending_records") or []
            has_sent_pending = any(str(r.get("capture_uuid") or "") in sent_uuids for r in pend_recs)
            if (not st.get("busy")) and int(st.get("pending_writes") or 0) == 0 and not has_sent_pending:
                return True, st, ""
        except Exception as exc:
            last_err = f"{type(exc).__name__}:{exc}"
        rem_sleep = deadline - time.monotonic()
        if rem_sleep <= 0.0:
            return False, last_st, last_err or "viewer_idle_wait_timeout"
        _poll_sleep(sleep_fn, min(0.12, rem_sleep))


def _wait_viewer_commit(
    viewer_url: str,
    st_id: str,
    capture_uuid: str,
    timeout_s: float = 20.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[bool, str]:
    """Wait until background archival finishes and verify (st_id, capture_uuid) committed into records."""
    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        st = _http_get_json(f"{viewer_url}/api/status", timeout=5.0)
        recs = st.get("records") or []
        precs = st.get("pending_records") or []
        in_recs = any(
            str(r.get("id")) == st_id and (not capture_uuid or str(r.get("capture_uuid") or "") == capture_uuid)
            for r in recs
        )
        in_precs = any(
            str(r.get("id")) == st_id and (not capture_uuid or str(r.get("capture_uuid") or "") == capture_uuid)
            for r in precs
        )
        if in_recs:
            if int(st.get("pending_writes") or 0) == 0:
                return True, ""
        elif int(st.get("pending_writes") or 0) == 0 and not in_precs:
            return False, f"station_rolled_back({st_id}): {st.get('error', '')}"
        _poll_sleep(sleep_fn, 0.08)
    return False, f"commit_wait_timeout({st_id})"


def _cleanup_anchor_shots(
    vurl: str,
    sent_uuids: list[str],
    *,
    anchor_token: str | None = None,
    timeout_s: float = 25.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[str]:
    """Wait for Viewer idle and atomically undo ONLY tail records whose capture_uuid belongs to this run."""
    warnings: list[str] = []
    sent_set = set(sent_uuids)
    if not sent_set:
        return warnings

    ok_idle, st_cur, err_idle = _wait_viewer_idle(vurl, sent_set, timeout_s=timeout_s, sleep_fn=sleep_fn)
    if not ok_idle:
        warnings.append(f"viewer_not_idle_before_undo({err_idle})")
    if st_cur is None:
        warnings.append("cleanup_status_unavailable")
        return warnings

    max_iters = len(sent_uuids) + 4
    for _ in range(max_iters):
        recs_cur = st_cur.get("records") or []
        present = [r for r in recs_cur if str(r.get("capture_uuid") or "") in sent_set]
        if not present:
            break
        tail = recs_cur[-1]
        tail_id = str(tail.get("id") or "")
        tail_uuid = str(tail.get("capture_uuid") or "")
        if tail_uuid not in sent_set:
            warnings.append(
                f"non_anchor_tail_blocks_undo(tail_id={tail_id},tail_uuid={tail_uuid},remaining_anchor={len(present)})"
            )
            break
        undo_body: dict[str, Any] = {"expected_id": tail_id, "expected_capture_uuid": tail_uuid}
        if anchor_token:
            undo_body["anchor_token"] = anchor_token
        try:
            u_code, u_res = _http_post_json(f"{vurl}/api/undo", undo_body, timeout=20.0)
        except Exception as exc:
            warnings.append(f"undo_exc({tail_id},{tail_uuid}):{type(exc).__name__}:{exc}")
            break
        if (
            u_code != 200
            or not u_res.get("ok")
            or str(u_res.get("removed") or "") != tail_id
            or str(u_res.get("removed_capture_uuid") or "") != tail_uuid
        ):
            warnings.append(f"undo_failed({tail_id},{tail_uuid}):http={u_code}:{u_res}")
            break
        try:
            st_cur = _http_get_json(f"{vurl}/api/status", timeout=8.0)
        except Exception as exc:
            warnings.append(f"post_undo_status_exc:{type(exc).__name__}:{exc}")
            return warnings

    # Final verification: zero records or pending_records from sent_uuids may remain
    try:
        st_fin = _http_get_json(f"{vurl}/api/status", timeout=8.0)
        rem_recs = [
            f"{r.get('id')}:{r.get('capture_uuid')}"
            for r in (st_fin.get("records") or [])
            if str(r.get("capture_uuid") or "") in sent_set
        ]
        rem_pend = [
            f"{r.get('id')}:{r.get('capture_uuid')}"
            for r in (st_fin.get("pending_records") or [])
            if str(r.get("capture_uuid") or "") in sent_set
        ]
        if rem_recs or rem_pend:
            msg = f"orphaned_anchor_records(records={rem_recs},pending={rem_pend})"
            if msg not in warnings:
                warnings.append(msg)
    except Exception as exc:
        warnings.append(f"final_cleanup_verify_exc:{type(exc).__name__}:{exc}")
    return warnings


def _reconcile_reload_after_error(
    vurl: str,
    out_sha: str,
    seq_before: int,
    *,
    timeout_s: float = 20.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[str, str]:
    """Poll Viewer reload_state until reload finishes or times out -> ('verified'|'failed'|'indeterminate', detail)."""
    deadline = time.monotonic() + float(timeout_s)
    last_sha = ""
    last_rs: dict[str, Any] = {}
    last_err = ""
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            return (
                "indeterminate",
                f"in_progress={last_rs.get('in_progress')},seq={last_rs.get('seq')},live_sha={last_sha[:12]},err={last_err}",
            )
        try:
            st = _http_get_json(f"{vurl}/api/status", timeout=min(8.0, max(0.01, rem)))
            last_sha = str(st.get("calib_sha256") or "")
            last_rs = st.get("reload_state") if isinstance(st.get("reload_state"), dict) else {}
            in_prog = bool(last_rs.get("in_progress"))
            seq_now = int(last_rs.get("seq") or 0)
            if (not in_prog) and last_sha == out_sha:
                return "verified", f"live_sha={last_sha[:12]},seq={seq_now}"
            if (not in_prog) and seq_now > seq_before:
                if last_rs.get("last_ok") is False:
                    return "failed", f"server_reload_error={last_rs.get('last_error', '')},live_sha={last_sha[:12]}"
                if last_sha != out_sha:
                    return "failed", f"server_loaded_other_sha(got={last_sha[:12]},expected={out_sha[:12]})"
        except Exception as exc:
            last_err = f"{type(exc).__name__}:{exc}"
        rem_sleep = deadline - time.monotonic()
        if rem_sleep <= 0.0:
            return (
                "indeterminate",
                f"in_progress={last_rs.get('in_progress')},seq={last_rs.get('seq')},live_sha={last_sha[:12]},err={last_err}",
            )
        _poll_sleep(sleep_fn, min(0.12, rem_sleep))


def _collect_live_protected_paths(st: dict[str, Any]) -> tuple[list[pathlib.Path], list[pathlib.Path]]:
    """Collect Viewer's protected capture directory subtree and active optical asset files."""
    protected_files: list[pathlib.Path] = []
    protected_dirs: list[pathlib.Path] = []
    if st.get("out_dir"):
        vod = pathlib.Path(str(st["out_dir"]))
        protected_dirs.append(vod)
        protected_files.extend([
            vod / "records.json",
            vod / "measurements.csv",
            vod / "capture_note.txt",
            vod / "analysis" / "b1_campaign" / "records.json",
            vod / "analysis" / "b1_campaign" / "measurements.csv",
        ])
    for k_asset in ("calib_path", "white_src", "centers_path", "dark_src"):
        v_asset = str(st.get(k_asset) or "").strip()
        if v_asset and v_asset not in ("uniform_fallback", "scalar_94.5_fallback"):
            protected_files.append(pathlib.Path(v_asset))
    return protected_files, protected_dirs


def _end_anchor_session_verified(
    vurl: str,
    *,
    anchor_token: str | None = None,
    client_session_id: str | None = None,
    timeout_s: float = 25.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Retryably end server anchor session and confirm via /api/status that our session is released."""
    payload: dict[str, Any] = {"timeout_s": float(timeout_s)}
    if anchor_token:
        payload["anchor_token"] = anchor_token
    if client_session_id:
        payload["client_session_id"] = client_session_id
    if "anchor_token" not in payload and "client_session_id" not in payload:
        return True, "no_session_key", None

    last_detail = ""
    last_st: dict[str, Any] | None = None
    for attempt in range(3):
        if attempt > 0:
            _poll_sleep(sleep_fn, 0.15)
        try:
            code, res = _http_post_json(f"{vurl}/api/anchor/end", payload, timeout=float(timeout_s) + 10.0)
            if code != 200 or not res.get("ok"):
                last_detail = f"http={code},resp={res}"
        except Exception as exc:
            last_detail = f"{type(exc).__name__}:{exc}"
        # Always confirm actual Viewer lock state AND server tombstone via /api/status!
        try:
            st = _http_get_json(f"{vurl}/api/status", timeout=8.0)
            last_st = st
            active = bool(st.get("anchor_session_active"))
            active_cid = str(st.get("anchor_client_session_id") or "")
            ended_cids = st.get("ended_anchor_cids") or []
            tombstoned = (not client_session_id) or (client_session_id in ended_cids)
            released_ours = (not active) or (bool(client_session_id) and active_cid != client_session_id)
            if released_ours and tombstoned:
                return True, "released", st
            if not tombstoned:
                last_detail = f"tombstone_unconfirmed(cid={client_session_id},active={active},last={last_detail})"
            else:
                last_detail = f"still_active(phase={st.get('anchor_session_phase')},last={last_detail})"
        except Exception as exc:
            last_detail = f"status_check_exc={type(exc).__name__}:{exc};end={last_detail}"
    return False, last_detail or "anchor_end_unverified", last_st


def _begin_anchor_session_retryable(
    vurl: str,
    *,
    ttl_s: float,
    allow_nonempty: bool,
    client_session_id: str,
    cleanup_timeout_s: float = 25.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[bool, dict[str, Any], str]:
    """Open an idempotent server anchor session; on ANY failure/abort cancel & tombstone client_session_id."""
    payload = {
        "ttl_s": float(ttl_s),
        "allow_nonempty": bool(allow_nonempty),
        "client_session_id": client_session_id,
    }
    last_err = ""
    last_resp: dict[str, Any] = {}
    try:
        for attempt in range(3):
            if attempt > 0:
                _poll_sleep(sleep_fn, 0.15)
            try:
                code, res = _http_post_json(f"{vurl}/api/anchor/begin", payload, timeout=20.0)
            except Exception as exc:
                last_err = f"{type(exc).__name__}:{exc}"
                continue
            if code == 200 and res.get("ok") and res.get("anchor_token"):
                return True, res, ""
            last_resp = res
            last_err = f"http={code},resp={res}"
            break
    except BaseException:
        _end_anchor_session_verified(
            vurl,
            client_session_id=client_session_id,
            timeout_s=float(cleanup_timeout_s),
            sleep_fn=sleep_fn,
        )
        raise

    # Always call /end(client_session_id) on ANY failed /begin sequence so:
    # (1) a session opened by an earlier lost-reply attempt is released, and
    # (2) client_session_id is tombstoned on the server so a delayed in-flight /begin can never open later!
    end_ok, end_detail, _ = _end_anchor_session_verified(
        vurl,
        client_session_id=client_session_id,
        timeout_s=float(cleanup_timeout_s),
        sleep_fn=sleep_fn,
    )
    prefix = "anchor_begin_failed" if last_resp else "anchor_begin_exc"
    return False, last_resp, f"{prefix}({last_err};release_ok={end_ok}:{end_detail})"


def run_live_anchor(
    viewer_url: str,
    base_calib_path: pathlib.Path,
    out_calib_path: pathlib.Path,
    *,
    report_path: pathlib.Path | None = None,
    n_shots: int = 5,
    mode: str = "steady5",
    interval_s: float = 15.0,
    manual_ref_m: float | None = None,
    allow_nonempty: bool = False,
    allow_preload_base: bool = False,
    allow_uniform_white: bool = False,
    allow_dark_fallback: bool = False,
    require_temp: bool = False,
    cleanup_viewer_shots: bool = True,
    min_valid_shots: int = 3,
    min_clean_frac: float = 0.80,
    max_cx_offset_px: float = 30.0,
    max_z_spread_m: float = 0.15,
    max_std_mpx: float = 1.5,
    max_ptp_mpx: float = 3.0,
    max_se_mpx: float | None = None,
    max_jump_mpx: float = 20.0,
    max_temp_span_c: float = 0.5,
    cleanup_timeout_s: float = 25.0,
    reload_reconcile_timeout_s: float = 20.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Capture N spaced shots inside an isolated Viewer anchor session, anchor zero-point, seal, and hot-reload."""
    base_p = pathlib.Path(base_calib_path).resolve()
    out_p = pathlib.Path(out_calib_path).resolve()
    rep_p = pathlib.Path(report_path).resolve() if report_path is not None else None
    _validate_distinct_paths(base_p=base_p, out_p=out_p, rep_p=rep_p)
    if not base_p.is_file():
        raise FileNotFoundError(f"Base calibration not found: {base_p}")

    if int(min_valid_shots) < 2:
        raise ValueError(f"min_valid_shots must be >= 2, got {min_valid_shots}")
    if int(n_shots) < int(min_valid_shots):
        raise ValueError(f"n_shots ({n_shots}) must be >= min_valid_shots ({min_valid_shots})")

    base_calib = json.loads(base_p.read_text(encoding="utf-8"))
    base_sha = _sha256_file(base_p)
    est_name = str(base_calib.get("estimator") or "").strip()
    is_blend = bool(est_name in ("blend_esf_jf49", "blend_fftbp_jf49") or base_calib.get("blend_components"))
    req_ests = _required_component_estimators(base_calib)
    vurl = viewer_url.rstrip("/")

    st0 = _http_get_json(f"{vurl}/api/status", timeout=8.0)
    p_files0, p_dirs0 = _collect_live_protected_paths(st0)
    _validate_distinct_paths(
        base_p=base_p, out_p=out_p, rep_p=rep_p, input_paths=p_files0, protected_dirs=p_dirs0
    )

    def _fail_early(reason: str, *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        rep: dict[str, Any] = {
            "estimator": est_name,
            "required_estimators": req_ests,
            "viewer_url": vurl,
            "fail_reason": reason,
        }
        if extra:
            rep.update(extra)
        if rep_p is not None:
            _atomic_write_json(rep_p, rep)
        return {"ok": False, "reason": reason, "report": rep, "out_calib_path": None}

    def _check_status_preflight(st_chk: dict[str, Any], *, check_session_busy: bool) -> tuple[str | None, bool]:
        if st_chk.get("capture_only"):
            return "viewer_in_capture_only_mode", False
        if check_session_busy:
            if st_chk.get("busy"):
                return "viewer_busy", False
            if st_chk.get("anchor_session_active"):
                return f"viewer_anchor_session_already_active(phase={st_chk.get('anchor_session_phase')})", False
        if int(st_chk.get("pending_writes") or 0) > 0:
            return f"viewer_pending_writes({st_chk.get('pending_writes')})", False
        cam_st = st_chk.get("cam") or {}
        if not bool(cam_st.get("fresh")):
            return "camera_not_fresh", False
        if manual_ref_m is None and not bool((st_chk.get("lidar") or {}).get("scanning")):
            return "lidar_not_scanning_and_no_manual_ref_m", False
        recs_chk = st_chk.get("records") or []
        if recs_chk and not allow_nonempty:
            return (
                f"viewer_has_existing_records(n={len(recs_chk)}); use clean session or pass --allow-nonempty",
                False,
            )
        base_exp = base_calib.get("exp_ms")
        live_exp = cam_st.get("exp_ms")
        if base_exp is not None and live_exp is not None:
            if int(round(float(live_exp))) != int(round(float(base_exp))):
                return (
                    f"camera_exp_ms_mismatch(live={int(round(float(live_exp)))},base={int(round(float(base_exp)))})",
                    False,
                )
        live_w_src = str(st_chk.get("white_src") or "").strip()
        if (not st_chk.get("has_white") or live_w_src in ("", "uniform_fallback")) and not allow_uniform_white:
            return "viewer_missing_real_white_field", False

        need_pl = False
        if st_chk.get("has_calib"):
            live_sha = str(st_chk.get("calib_sha256") or "")
            live_est = str(st_chk.get("calib_estimator") or "")
            live_blend = [str(c) for c in (st_chk.get("calib_blend_components") or [])]
            compatible = (live_sha == base_sha) or (
                live_est == est_name and ((not is_blend) or (live_blend == req_ests))
            )
            if not compatible:
                if not allow_preload_base:
                    return (
                        f"viewer_calib_mismatch(live_est={live_est},live_blend={live_blend},base_est={est_name},"
                        f"base_blend={req_ests if is_blend else []}); reload manually or pass --allow-preload-base",
                        False,
                    )
                base_white = str(base_calib.get("white_path") or "").strip()
                if (
                    live_w_src
                    and base_white
                    and _norm_resolved_path(pathlib.Path(live_w_src)) != _norm_resolved_path(pathlib.Path(base_white))
                ):
                    return f"refuse_preload_would_clobber_live_white(live={live_w_src},base={base_white})", False
                need_pl = True
        return None, need_pl

    pre_err, _ = _check_status_preflight(st0, check_session_busy=True)
    if pre_err is not None:
        return _fail_early(pre_err)

    # Open idempotent server-side isolated anchor session (blocks formal captures/white/exposure until verified /end!)
    client_session_id = uuid.uuid4().hex
    session_ttl_s = max(120.0, float(n_shots) * (float(interval_s) + 50.0) + 90.0)
    try:
        ok_bg, res_bg, err_bg = _begin_anchor_session_retryable(
            vurl,
            ttl_s=session_ttl_s,
            allow_nonempty=bool(allow_nonempty),
            client_session_id=client_session_id,
            cleanup_timeout_s=float(cleanup_timeout_s),
            sleep_fn=sleep_fn,
        )
    except KeyboardInterrupt:
        _fail_early("aborted:KeyboardInterrupt:begin_anchor_session", extra={"aborted_by": "KeyboardInterrupt"})
        raise
    if not ok_bg:
        return _fail_early(err_bg)
    anchor_token = str(res_bg["anchor_token"])
    anchor_run_dir = str(res_bg.get("anchor_run_dir") or "")

    shots: list[dict[str, Any]] = []
    sent_uuids: list[str] = []
    capture_errors: list[str] = []
    cleanup_warnings: list[str] = []
    calc: dict[str, Any] = {
        "ok": False,
        "reason": "not_computed",
        "calib": None,
        "report": {
            "estimator": est_name,
            "required_estimators": req_ests,
            "viewer_url": vurl,
            "anchor_run_dir": anchor_run_dir,
            "n_shots_total": 0,
            "capture_errors": capture_errors,
            "kept_ids": [],
            "mad_dropped_ids": [],
            "gates": {},
        },
    }
    aborted_exc: BaseException | None = None
    session_released = False

    def _release_now() -> tuple[bool, str, dict[str, Any] | None]:
        nonlocal session_released
        if session_released:
            return True, "already_released", None
        ok_end, det_end, st_fin = _end_anchor_session_verified(
            vurl,
            anchor_token=anchor_token,
            client_session_id=client_session_id,
            timeout_s=float(cleanup_timeout_s),
            sleep_fn=sleep_fn,
        )
        if ok_end:
            session_released = True
        return ok_end, det_end, st_fin

    try:
        # Re-read locked status snapshot AFTER holding session lock and RE-VALIDATE protected paths & preflight!
        st_locked = _http_get_json(f"{vurl}/api/status", timeout=8.0)
        p_files_lk, p_dirs_lk = _collect_live_protected_paths(st_locked)
        _validate_distinct_paths(
            base_p=base_p, out_p=out_p, rep_p=rep_p, input_paths=p_files_lk, protected_dirs=p_dirs_lk
        )
        locked_err, need_preload = _check_status_preflight(st_locked, check_session_busy=False)
        if locked_err is not None:
            end_ok, end_det, _ = _release_now()
            return _fail_early(locked_err, extra={"session_released": end_ok, "session_end_detail": end_det})

        if need_preload:
            code_rl0, res_rl0 = _http_post_json(
                f"{vurl}/api/reload_calib",
                {"calib_path": str(base_p), "expected_sha256": base_sha, "anchor_token": anchor_token},
                timeout=20.0,
            )
            if code_rl0 != 200 or not res_rl0.get("ok") or str(res_rl0.get("sha256") or "") != base_sha:
                end_ok, end_det, _ = _release_now()
                return _fail_early(
                    f"preload_base_calib_failed({code_rl0}): {res_rl0.get('error', '')}",
                    extra={"session_released": end_ok, "session_end_detail": end_det},
                )
            st_locked = _http_get_json(f"{vurl}/api/status", timeout=8.0)
            p_files_lk2, p_dirs_lk2 = _collect_live_protected_paths(st_locked)
            _validate_distinct_paths(
                base_p=base_p, out_p=out_p, rep_p=rep_p, input_paths=p_files_lk2, protected_dirs=p_dirs_lk2
            )

        initial_records_count = len(st_locked.get("records") or [])
        live_assets = {
            "white_src": str(st_locked.get("white_src") or "").strip(),
            "white_sha256": str(st_locked.get("white_sha256") or "").strip(),
            "centers_path": str(st_locked.get("centers_path") or "").strip(),
            "centers_sha256": str(st_locked.get("centers_sha256") or "").strip(),
            "dark_src": str(st_locked.get("dark_src") or "").strip(),
            "dark_sha256": str(st_locked.get("dark_sha256") or "").strip(),
        }

        try:
            for i in range(int(n_shots)):
                if i > 0 and float(interval_s) > 0.0:
                    sleep_fn(float(interval_s))
                shot_uuid = uuid.uuid4().hex
                sent_uuids.append(shot_uuid)
                body: dict[str, Any] = {
                    "mode": str(mode),
                    "capture_uuid": shot_uuid,
                    "anchor_token": anchor_token,
                }
                if manual_ref_m is not None:
                    body["manual_ref_m"] = float(manual_ref_m)
                try:
                    code, res = _http_post_json(f"{vurl}/api/capture", body, timeout=45.0)
                except Exception as exc:
                    capture_errors.append(f"shot_{i + 1}:exc={type(exc).__name__}:{exc}")
                    _wait_viewer_idle(
                        vurl,
                        set(sent_uuids),
                        timeout_s=min(15.0, float(cleanup_timeout_s)),
                        sleep_fn=sleep_fn,
                    )
                    continue
                if code != 200 or not res.get("ok") or not isinstance(res.get("record"), dict):
                    capture_errors.append(f"shot_{i + 1}:http={code}:{res.get('error', '')}")
                    continue
                rec = res["record"]
                sid = str(rec["id"])
                rec_uuid = str(rec.get("capture_uuid") or "")
                if rec_uuid != shot_uuid:
                    capture_errors.append(f"shot_{i + 1}({sid}):capture_uuid_mismatch(got={rec_uuid},expected={shot_uuid})")
                    continue
                if res.get("isolated_anchor"):
                    shots.append(rec)
                else:
                    ok_c, err_c = _wait_viewer_commit(vurl, sid, shot_uuid, timeout_s=20.0, sleep_fn=sleep_fn)
                    if ok_c:
                        shots.append(rec)
                    else:
                        capture_errors.append(f"shot_{i + 1}({sid}):{err_c}")

            calc = compute_anchored_calib(
                base_calib,
                shots,
                base_calib_path=str(base_p),
                base_calib_sha256=base_sha,
                manual_ref_m=manual_ref_m,
                min_valid_shots=min_valid_shots,
                min_clean_frac=min_clean_frac,
                max_cx_offset_px=max_cx_offset_px,
                max_z_spread_m=max_z_spread_m,
                max_std_mpx=max_std_mpx,
                max_ptp_mpx=max_ptp_mpx,
                max_jump_mpx=max_jump_mpx,
                max_temp_span_c=max_temp_span_c,
                allow_uniform_white=allow_uniform_white,
                allow_dark_fallback=allow_dark_fallback,
                require_temp=require_temp,
                live_assets=live_assets,
            )
            calc["report"]["capture_errors"] = capture_errors
            calc["report"]["required_estimators"] = req_ests
            calc["report"]["viewer_url"] = vurl
            calc["report"]["anchor_run_dir"] = anchor_run_dir
        except BaseException as exc:
            aborted_exc = exc
            calc["ok"] = False
            calc["calib"] = None
            calc["reason"] = f"aborted:{type(exc).__name__}:{exc}"
            calc["report"]["fail_reason"] = calc["reason"]
            calc["report"]["aborted_by"] = f"{type(exc).__name__}: {exc}"
            calc["report"]["capture_errors"] = capture_errors
            calc["report"]["n_shots_total"] = len(shots)
        finally:
            # Seal captures FIRST under server lock: waits for any active capture/flush, blocks all late anchor shots!
            try:
                s_code, s_res = _http_post_json(
                    f"{vurl}/api/anchor/seal",
                    {"anchor_token": anchor_token, "timeout_s": float(cleanup_timeout_s)},
                    timeout=float(cleanup_timeout_s) + 10.0,
                )
                if s_code != 200 or not s_res.get("ok"):
                    cleanup_warnings.append(f"anchor_seal_failed(http={s_code},resp={s_res})")
            except Exception as exc:
                cleanup_warnings.append(f"anchor_seal_exc({type(exc).__name__}:{exc})")

            if cleanup_viewer_shots and sent_uuids:
                cleanup_warnings.extend(
                    _cleanup_anchor_shots(
                        vurl,
                        sent_uuids,
                        anchor_token=anchor_token,
                        timeout_s=float(cleanup_timeout_s),
                        sleep_fn=sleep_fn,
                    )
                )
            calc["report"]["cleanup_warnings"] = cleanup_warnings
            calc["report"]["sent_capture_uuids"] = list(sent_uuids)
            if aborted_exc is not None:
                end_ok, end_det, _ = _release_now()
                calc["report"]["session_released"] = end_ok
                calc["report"]["session_end_detail"] = end_det
                if rep_p is not None:
                    try:
                        _atomic_write_json(rep_p, calc["report"])
                    except Exception:
                        pass

        if aborted_exc is not None:
            if isinstance(aborted_exc, KeyboardInterrupt):
                raise aborted_exc
            return {"ok": False, "reason": calc["reason"], "report": calc["report"], "out_calib_path": None}

        if cleanup_warnings:
            end_ok, end_det, _ = _release_now()
            calc["report"]["session_released"] = end_ok
            calc["report"]["session_end_detail"] = end_det
            reason = "cleanup_incomplete:" + ";".join(cleanup_warnings)
            calc["report"]["fail_reason"] = reason
            if rep_p is not None:
                _atomic_write_json(rep_p, calc["report"])
            return {"ok": False, "reason": reason, "report": calc["report"], "out_calib_path": None}

        if not calc["ok"] or calc["calib"] is None:
            end_ok, end_det, _ = _release_now()
            calc["report"]["session_released"] = end_ok
            calc["report"]["session_end_detail"] = end_det
            if rep_p is not None:
                _atomic_write_json(rep_p, calc["report"])
            return {"ok": False, "reason": calc["reason"], "report": calc["report"], "out_calib_path": None}

        # Verify formal record count & reload sequence before writing and hot-reloading while anchor_token holds session!
        st_pre_rl = _http_get_json(f"{vurl}/api/status", timeout=8.0)
        pre_rl_recs = st_pre_rl.get("records") or []
        if len(pre_rl_recs) != initial_records_count:
            end_ok, end_det, _ = _release_now()
            calc["report"]["session_released"] = end_ok
            calc["report"]["session_end_detail"] = end_det
            reason = f"unexpected_records_before_reload(got={len(pre_rl_recs)},expected={initial_records_count})"
            calc["report"]["fail_reason"] = reason
            if rep_p is not None:
                _atomic_write_json(rep_p, calc["report"])
            return {"ok": False, "reason": reason, "report": calc["report"], "out_calib_path": None}
        seq_before = int((st_pre_rl.get("reload_state") or {}).get("seq") or 0)

        _atomic_write_json(out_p, calc["calib"])
        out_sha = _sha256_file(out_p)
        calc["report"]["out_calib_path"] = str(out_p)
        calc["report"]["out_calib_sha256"] = out_sha
        calc["report"]["reload_status"] = "pending"
        if rep_p is not None:
            _atomic_write_json(rep_p, calc["report"])

        reload_ok = False
        reload_fail_reason = ""
        try:
            code_rl, res_rl = _http_post_json(
                f"{vurl}/api/reload_calib",
                {
                    "calib_path": str(out_p),
                    "expected_sha256": out_sha,
                    "anchor_token": anchor_token,
                    "expected_records_count": initial_records_count,
                },
                timeout=20.0,
            )
            if code_rl == 200 and res_rl.get("ok") and str(res_rl.get("sha256", "")) == out_sha:
                calc["report"]["reload_status"] = "ok"
                reload_ok = True
            else:
                calc["report"]["reload_status"] = "failed"
                reload_fail_reason = f"reload_anchored_calib_failed(http={code_rl},resp={res_rl})"
        except Exception as exc:
            # Query Viewer's reload_state until in_progress clears or deadline expires (never report false 'failed'!)
            rec_state, rec_detail = _reconcile_reload_after_error(
                vurl,
                out_sha,
                seq_before,
                timeout_s=float(reload_reconcile_timeout_s),
                sleep_fn=sleep_fn,
            )
            if rec_state == "verified":
                calc["report"]["reload_status"] = "verified_via_status_after_http_error"
                calc["report"]["reload_warning"] = f"{type(exc).__name__}: {exc} ({rec_detail})"
                reload_ok = True
            elif rec_state == "indeterminate":
                calc["report"]["reload_status"] = "indeterminate"
                reload_fail_reason = f"reload_anchored_calib_indeterminate({type(exc).__name__}:{exc};{rec_detail})"
            else:
                calc["report"]["reload_status"] = "failed"
                reload_fail_reason = f"reload_anchored_calib_failed({type(exc).__name__}:{exc};{rec_detail})"

        # MUST release & verify viewer is completely idle/unlocked/settled AND live calib_sha256 == out_sha!
        end_ok, end_det, st_final = _release_now()
        calc["report"]["session_released"] = end_ok
        calc["report"]["session_end_detail"] = end_det

        if not reload_ok:
            calc["report"]["fail_reason"] = reload_fail_reason
            if rep_p is not None:
                _atomic_write_json(rep_p, calc["report"])
            return {"ok": False, "reason": reload_fail_reason, "report": calc["report"], "out_calib_path": str(out_p)}

        if not end_ok:
            reason = f"anchor_session_release_failed({end_det})"
            calc["report"]["fail_reason"] = reason
            if rep_p is not None:
                _atomic_write_json(rep_p, calc["report"])
            return {"ok": False, "reason": reason, "report": calc["report"], "out_calib_path": str(out_p)}

        # If a concurrent reload, capture, or exposure switch started right after /end, wait until settled!
        handoff_status_err = ""
        if st_final is not None:
            handoff_deadline = time.monotonic() + float(reload_reconcile_timeout_s)
            while True:
                rs_fin = st_final.get("reload_state") if isinstance(st_final.get("reload_state"), dict) else {}
                cam_fin_loop = st_final.get("cam") if isinstance(st_final.get("cam"), dict) else {}
                settled = (
                    (not bool(rs_fin.get("in_progress")))
                    and (not bool(st_final.get("busy")))
                    and (not bool(cam_fin_loop.get("exp_pending")))
                )
                if settled:
                    break
                rem = handoff_deadline - time.monotonic()
                if rem <= 0.0:
                    break
                _poll_sleep(sleep_fn, min(0.08, rem))
                rem = handoff_deadline - time.monotonic()
                if rem <= 0.0:
                    break
                try:
                    st_final = _http_get_json(f"{vurl}/api/status", timeout=min(8.0, max(0.01, rem)))
                    handoff_status_err = ""
                except Exception as exc:
                    handoff_status_err = f"{type(exc).__name__}:{exc}"

        rs_fin = st_final.get("reload_state") if isinstance((st_final or {}).get("reload_state"), dict) else {}
        cam_fin = st_final.get("cam") if isinstance((st_final or {}).get("cam"), dict) else {}
        live_sha_final = str((st_final or {}).get("calib_sha256") or "")
        calc["report"]["final_live_calib_sha256"] = live_sha_final
        if handoff_status_err:
            calc["report"]["handoff_status_error"] = handoff_status_err

        def _fail_handoff(reason: str) -> dict[str, Any]:
            if handoff_status_err:
                reason = f"{reason};status_err={handoff_status_err}"
            calc["report"]["fail_reason"] = reason
            if rep_p is not None:
                _atomic_write_json(rep_p, calc["report"])
            return {"ok": False, "reason": reason, "report": calc["report"], "out_calib_path": str(out_p)}

        if bool(rs_fin.get("in_progress")):
            return _fail_handoff(
                f"viewer_reload_in_progress_at_handoff(target={str(rs_fin.get('target_sha256') or '')[:12]})"
            )
        if bool((st_final or {}).get("busy")):
            return _fail_handoff("viewer_busy_at_handoff")
        if bool(cam_fin.get("exp_pending")):
            return _fail_handoff("viewer_exp_pending_at_handoff")
        if bool((st_final or {}).get("anchor_session_active")):
            return _fail_handoff(f"viewer_locked_after_handoff(phase={(st_final or {}).get('anchor_session_phase')})")
        if live_sha_final != out_sha:
            return _fail_handoff(f"final_live_calib_sha_mismatch(live={live_sha_final[:12]},expected={out_sha[:12]})")

        # Verify live optical state (white/centers/dark hashes & camera exp_ms) still matches anchored calib!
        out_cal = calc["calib"]
        if out_cal.get("white_mode") == "uniform_fallback":
            if bool((st_final or {}).get("has_white")):
                return _fail_handoff("final_live_white_mismatch(expected=uniform_fallback,got=real_white)")
        elif out_cal.get("white_sha256"):
            live_w_sha = str((st_final or {}).get("white_sha256") or "")
            if live_w_sha != str(out_cal["white_sha256"]):
                return _fail_handoff(
                    f"final_live_white_sha_mismatch(live={live_w_sha[:12]},expected={str(out_cal['white_sha256'])[:12]})"
                )
        if out_cal.get("centers_sha256"):
            live_c_sha = str((st_final or {}).get("centers_sha256") or "")
            if live_c_sha != str(out_cal["centers_sha256"]):
                return _fail_handoff(
                    f"final_live_centers_sha_mismatch(live={live_c_sha[:12]},expected={str(out_cal['centers_sha256'])[:12]})"
                )
        if out_cal.get("dark_mode") == "scalar_94.5_fallback":
            live_d_src = str((st_final or {}).get("dark_src") or "")
            if live_d_src and live_d_src != "scalar_94.5_fallback":
                return _fail_handoff(f"final_live_dark_mismatch(live={live_d_src},expected=scalar_94.5_fallback)")
        elif out_cal.get("dark_sha256"):
            live_d_sha = str((st_final or {}).get("dark_sha256") or "")
            if live_d_sha != str(out_cal["dark_sha256"]):
                return _fail_handoff(
                    f"final_live_dark_sha_mismatch(live={live_d_sha[:12]},expected={str(out_cal['dark_sha256'])[:12]})"
                )
        if out_cal.get("exp_ms") is not None:
            if cam_fin.get("exp_ms") is None or not math.isfinite(float(cam_fin["exp_ms"])):
                return _fail_handoff(
                    f"final_live_exp_ms_missing(expected={int(round(float(out_cal['exp_ms'])))})"
                )
            if int(round(float(cam_fin["exp_ms"]))) != int(round(float(out_cal["exp_ms"]))):
                return _fail_handoff(
                    f"final_live_exp_ms_mismatch(live={int(round(float(cam_fin['exp_ms'])))},"
                    f"expected={int(round(float(out_cal['exp_ms'])))})"
                )

        if rep_p is not None:
            _atomic_write_json(rep_p, calc["report"])
        return {
            "ok": True,
            "reason": "",
            "out_calib_path": str(out_p),
            "out_calib_sha256": out_sha,
            "report": calc["report"],
        }
    finally:
        # Final safety net: always release server-side anchor session lock on any unexpected exit path!
        if not session_released:
            _end_anchor_session_verified(
                vurl,
                anchor_token=anchor_token,
                client_session_id=client_session_id,
                timeout_s=float(cleanup_timeout_s),
                sleep_fn=sleep_fn,
            )


def _load_offline_shots(
    from_path: pathlib.Path,
    station_ids: Sequence[str] | None = None,
    last_n: int | None = None,
) -> tuple[list[dict[str, Any]], list[pathlib.Path]]:
    p = pathlib.Path(from_path)
    used_inputs: list[pathlib.Path] = [p.resolve()]
    if p.is_file():
        recs = json.loads(p.read_text(encoding="utf-8-sig"))
    elif (p / "records.json").is_file():
        rp = (p / "records.json").resolve()
        used_inputs.append(rp)
        recs = json.loads(rp.read_text(encoding="utf-8-sig"))
    elif p.is_dir():
        recs = []
        for d in sorted(p.iterdir()):
            mp = d / "meta.json"
            if d.is_dir() and d.name.lower().startswith(("pos_", "anchor_")) and mp.is_file():
                used_inputs.append(mp.resolve())
                recs.append(json.loads(mp.read_text(encoding="utf-8")))
    else:
        raise FileNotFoundError(f"Offline source not found: {p}")
    if not isinstance(recs, list):
        raise ValueError(f"Expected list of station records in {p}")
    if station_ids:
        want = [str(s) for s in station_ids]
        want_set = set(want)
        recs = [r for r in recs if str(r.get("id")) in want_set]
        found_set = {str(r.get("id")) for r in recs}
        missing = [s for s in want if s not in found_set]
        if missing:
            raise ValueError(f"Requested station_ids not found: {','.join(missing)}")
    elif last_n is not None and int(last_n) > 0:
        recs = recs[-int(last_n):]
    return recs, used_inputs


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="One-click 9x9 B1 field zero-point anchor calibration")
    ap.add_argument("--base-calib", type=str, required=True, help="Frozen base calibration JSON (never overwritten)")
    ap.add_argument("--out-calib", type=str, default="", help="Output anchored calib JSON (auto-named if omitted)")
    ap.add_argument("--report", type=str, default="", help="Output audit report JSON (auto-named beside out-calib if omitted)")
    ap.add_argument("--viewer-url", type=str, default="http://127.0.0.1:8768", help="Running b1_9x9_ranging_viewer URL")
    ap.add_argument("--from-dir", type=str, default="", help="Offline mode: read records.json / pos_*/meta.json from dir or JSON file")
    ap.add_argument("--station-ids", type=str, default="", help="Offline mode: comma-separated station IDs to use as anchor")
    ap.add_argument("--last-n", type=int, default=0, help="Offline mode: use last N records")
    ap.add_argument("--n-shots", type=int, default=5, help="Live mode: number of anchor shots to capture")
    ap.add_argument("--mode", type=str, default="steady5", choices=("steady5", "steady10", "steady15", "fast"))
    ap.add_argument("--interval-s", type=float, default=15.0, help="Live mode: pause between anchor shots (s)")
    ap.add_argument("--manual-ref-m", type=float, default=None, help="Optional known target distance override (m)")
    ap.add_argument("--allow-nonempty", action="store_true", help="Allow live anchoring when Viewer already holds records")
    ap.add_argument("--allow-preload-base", action="store_true", help="Allow preloading base calib if Viewer has mismatched estimator")
    ap.add_argument("--allow-uniform-white", action="store_true", help="Allow anchoring without a real paired white field")
    ap.add_argument("--allow-dark-fallback", action="store_true", help="Allow scalar dark fallback when base calib specifies dark_path")
    ap.add_argument("--allow-mixed-ref-source", action="store_true", help="Offline mode: allow mixing lidar_apd2 and manual shots")
    ap.add_argument("--allow-missing-asset-files", action="store_true", help="Offline mode: skip local existence check for white/centers/dark paths")
    ap.add_argument("--require-temp", action="store_true", help="Require sensor_temp_c telemetry on all anchor shots")
    ap.add_argument("--keep-shots", action="store_true", help="Do not undo anchor shots from live Viewer")
    ap.add_argument("--min-valid-shots", type=int, default=3)
    ap.add_argument("--min-clean-frac", type=float, default=0.80)
    ap.add_argument("--max-cx-offset-px", type=float, default=30.0)
    ap.add_argument("--max-z-spread-m", type=float, default=0.15)
    ap.add_argument("--max-std-mpx", type=float, default=1.5)
    ap.add_argument("--max-ptp-mpx", type=float, default=3.0)
    ap.add_argument("--max-jump-mpx", type=float, default=20.0)
    ap.add_argument("--max-temp-span-c", type=float, default=0.5)
    args = ap.parse_args(argv)

    base_p = pathlib.Path(args.base_calib).resolve()
    ts_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_p = (
        pathlib.Path(args.out_calib).resolve()
        if args.out_calib
        else base_p.with_name(f"{base_p.stem}_anchored_{ts_tag}.json").resolve()
    )
    rep_p = (
        pathlib.Path(args.report).resolve()
        if args.report
        else out_p.with_name(f"{out_p.stem}_report.json").resolve()
    )

    if args.from_dir:
        from_p = pathlib.Path(args.from_dir)
        from_r = from_p.resolve()
        pre_inputs = [from_r]
        p_dirs_off: list[pathlib.Path] = []
        base_dir = from_r if from_r.is_dir() else from_r.parent
        p_dirs_off.append(base_dir)
        if from_r.is_dir():
            pre_inputs.append((from_r / "records.json").resolve())
        # Case-insensitive ancestor campaign root protection (Windows Analysis/B1_Campaign, _anchor_runs, pos_*/anchor_*)
        cur = base_dir
        for _ in range(4):
            cname = cur.name.lower()
            pname = cur.parent.name.lower()
            if cname == "b1_campaign" and pname == "analysis":
                p_dirs_off.append(cur.parent.parent)
                break
            if pname == "_anchor_runs":
                p_dirs_off.append(cur.parent.parent)
                break
            if cname.startswith(("pos_", "anchor_")):
                p_dirs_off.append(cur.parent)
            if cur.parent == cur:
                break
            cur = cur.parent
        try:
            _validate_distinct_paths(
                base_p=base_p, out_p=out_p, rep_p=rep_p, input_paths=pre_inputs, protected_dirs=p_dirs_off
            )
            shots, used_inputs = _load_offline_shots(
                from_p,
                station_ids=[s.strip() for s in args.station_ids.split(",") if s.strip()] if args.station_ids else None,
                last_n=args.last_n or None,
            )
            _validate_distinct_paths(
                base_p=base_p, out_p=out_p, rep_p=rep_p, input_paths=used_inputs, protected_dirs=p_dirs_off
            )
        except ValueError as exc:
            print(json.dumps({"ok": False, "reason": str(exc)}, ensure_ascii=False))
            return 2

        base_calib = json.loads(base_p.read_text(encoding="utf-8"))
        base_sha = _sha256_file(base_p)
        calc = compute_anchored_calib(
            base_calib,
            shots,
            base_calib_path=str(base_p),
            base_calib_sha256=base_sha,
            manual_ref_m=args.manual_ref_m,
            min_valid_shots=args.min_valid_shots,
            min_clean_frac=args.min_clean_frac,
            max_cx_offset_px=args.max_cx_offset_px,
            max_z_spread_m=args.max_z_spread_m,
            max_std_mpx=args.max_std_mpx,
            max_ptp_mpx=args.max_ptp_mpx,
            max_jump_mpx=args.max_jump_mpx,
            max_temp_span_c=args.max_temp_span_c,
            allow_uniform_white=args.allow_uniform_white,
            allow_dark_fallback=args.allow_dark_fallback,
            allow_mixed_ref_source=args.allow_mixed_ref_source,
            verify_asset_paths=not args.allow_missing_asset_files,
            require_temp=args.require_temp,
        )
        if not calc["ok"] or calc["calib"] is None:
            _atomic_write_json(rep_p, calc["report"])
            print(json.dumps({"ok": False, "reason": calc["reason"], "report": str(rep_p)}, ensure_ascii=False))
            return 2
        _atomic_write_json(out_p, calc["calib"])
        out_sha = _sha256_file(out_p)
        calc["report"]["out_calib_path"] = str(out_p)
        calc["report"]["out_calib_sha256"] = out_sha
        _atomic_write_json(rep_p, calc["report"])
        print(json.dumps({
            "ok": True,
            "out_calib": str(out_p),
            "sha256": out_sha,
            "z_anchor_m": calc["report"]["z_anchor_mean_m"],
            "kept_ids": calc["report"]["kept_ids"],
            "per_estimator": calc["report"]["gates"]["per_estimator"],
            "self_verify_mean_err_m": calc["report"]["self_verify_mean_err_m"],
            "self_verify_max_abs_err_m": calc["report"]["self_verify_max_abs_err_m"],
            "report": str(rep_p),
        }, indent=2, ensure_ascii=False))
        return 0

    try:
        res = run_live_anchor(
            args.viewer_url,
            base_p,
            out_p,
            report_path=rep_p,
            n_shots=args.n_shots,
            mode=args.mode,
            interval_s=args.interval_s,
            manual_ref_m=args.manual_ref_m,
            allow_nonempty=args.allow_nonempty,
            allow_preload_base=args.allow_preload_base,
            allow_uniform_white=args.allow_uniform_white,
            allow_dark_fallback=args.allow_dark_fallback,
            require_temp=args.require_temp,
            cleanup_viewer_shots=not args.keep_shots,
            min_valid_shots=args.min_valid_shots,
            min_clean_frac=args.min_clean_frac,
            max_cx_offset_px=args.max_cx_offset_px,
            max_z_spread_m=args.max_z_spread_m,
            max_std_mpx=args.max_std_mpx,
            max_ptp_mpx=args.max_ptp_mpx,
            max_jump_mpx=args.max_jump_mpx,
            max_temp_span_c=args.max_temp_span_c,
        )
    except ValueError as exc:
        print(json.dumps({"ok": False, "reason": str(exc)}, ensure_ascii=False))
        return 2
    except KeyboardInterrupt:
        print(json.dumps({"ok": False, "reason": "KeyboardInterrupt", "report": str(rep_p)}, ensure_ascii=False))
        return 130

    print(json.dumps({
        "ok": res["ok"],
        "reason": res.get("reason", ""),
        "out_calib": res.get("out_calib_path"),
        "sha256": res.get("out_calib_sha256"),
        "z_anchor_m": res.get("report", {}).get("z_anchor_mean_m"),
        "kept_ids": res.get("report", {}).get("kept_ids"),
        "mad_dropped_ids": res.get("report", {}).get("mad_dropped_ids"),
        "per_estimator": res.get("report", {}).get("gates", {}).get("per_estimator"),
        "self_verify_mean_err_m": res.get("report", {}).get("self_verify_mean_err_m"),
        "self_verify_max_abs_err_m": res.get("report", {}).get("self_verify_max_abs_err_m"),
        "cleanup_warnings": res.get("report", {}).get("cleanup_warnings"),
        "report": str(rep_p),
    }, indent=2, ensure_ascii=False))
    return 0 if res["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
