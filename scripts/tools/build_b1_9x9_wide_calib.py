"""Build frozen wide-range (pwlin_invz) or pooled far-field (linear_invz) calibrations for MARS-6500 9x9 Board 1.

Supports:
  - Continuous strictly-monotone piecewise-linear D_corr(1/Z) ('pwlin_invz', default knots 80 m and 55 m)
    with optional multi-session pooled far-field slope (per-session intercept nuisance, zero cross-session
    zero-point leakage).
  - Pooled far-field linear D_corr(1/Z) ('linear_invz') backup base calibration using the identical
    multi-session far-field slope estimator.
  - Leak-free grouped LODO (holding out the target station group from BOTH the pooled far-field slope
    and the piecewise fit) and full monotonicity / round-trip verification via b1_9x9_core + anchor_b1_9x9_zero.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import pathlib
import sys
import time
from typing import Any, Sequence

import numpy as np

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent.parent
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import anchor_b1_9x9_zero as anz  # noqa: E402
import b1_9x9_core as core  # noqa: E402

DEFAULT_ESTIMATORS: tuple[str, ...] = ("D_fft_bp_45v", "D_jf49")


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


def _load_records_from_path(path: pathlib.Path) -> list[dict[str, Any]]:
    p = pathlib.Path(path)
    if p.is_dir():
        cand = p / "records.json"
        if not cand.is_file():
            cand = p / "analysis" / "b1_campaign" / "records.json"
        p = cand
    raw = json.loads(p.read_text(encoding="utf-8-sig"))
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and isinstance(raw.get("records"), list):
        return raw["records"]
    raise ValueError(f"Unsupported records JSON structure in {p}")


def filter_clean_records(
    records: Sequence[dict[str, Any]],
    required_estimators: Sequence[str],
    *,
    min_z_m: float = 30.0,
    max_z_m: float = 115.0,
    min_clean_frac: float = 0.80,
    max_lidar_rms_mm: float = 25.0,
    min_cc_trace: float | None = 0.985,
    exclude_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter raw station records down to clean, non-occluded, unsaturated stations with valid LiDAR & LF."""
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    ex_set = exclude_ids or set()
    for idx, rec in enumerate(records):
        sid = str(rec.get("id") or f"rec_{idx + 1:03d}")
        reasons: list[str] = []
        if sid in ex_set:
            reasons.append("excluded_id")
        if rec.get("lf_ok") is False or rec.get("ok") is False:
            reasons.append("lf_not_ok")
        lidar = rec.get("lidar") if isinstance(rec.get("lidar"), dict) else {}
        if str(rec.get("ref_source") or "") != "manual":
            if rec.get("lidar_ref_valid") is False or lidar.get("ref_valid") is False:
                reasons.append("lidar_ref_invalid")
            if bool(lidar.get("ambiguous")):
                reasons.append("lidar_ambiguous")
        if bool(rec.get("occluded")) or bool(lidar.get("occluded")):
            reasons.append("occluded")
        if int(rec.get("roi_sat_px") or 0) > 0:
            reasons.append("roi_saturated")
        temp = rec.get("temporal") if isinstance(rec.get("temporal"), dict) else {}
        if bool(temp.get("degraded_gate")):
            reasons.append("degraded_gate")
        n_f = int(temp.get("n_frames") or rec.get("n_lf_frames") or 0)
        n_clean = temp.get("n_clean_strict")
        if n_f >= 4 and n_clean is not None and math.isfinite(float(n_clean)):
            if float(n_clean) / float(n_f) < float(min_clean_frac) - 1e-9:
                reasons.append(f"low_clean_frac({int(n_clean)}/{n_f})")
        if min_cc_trace is not None:
            cc_tr = temp.get("cc_trace")
            if isinstance(cc_tr, list) and cc_tr:
                if "keep_indices" in temp and temp.get("keep_indices") is not None:
                    keep_idx = temp.get("keep_indices")
                    if (
                        not isinstance(keep_idx, list)
                        or not keep_idx
                        or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 or i >= len(cc_tr) for i in keep_idx)
                    ):
                        reasons.append("invalid_keep_indices")
                        vals_cc = []
                    else:
                        raw_cc = [cc_tr[i] for i in keep_idx]
                        if any(isinstance(v, bool) or v is None or not math.isfinite(float(v)) for v in raw_cc):
                            reasons.append("invalid_cc_trace")
                            vals_cc = []
                        else:
                            vals_cc = [float(v) for v in raw_cc]
                else:
                    if any(isinstance(v, bool) or v is None or not math.isfinite(float(v)) for v in cc_tr):
                        reasons.append("invalid_cc_trace")
                        vals_cc = []
                    else:
                        vals_cc = [float(v) for v in cc_tr]
                if vals_cc and min(vals_cc) < float(min_cc_trace):
                    reasons.append(f"low_cc_trace({min(vals_cc):.4f}<{float(min_cc_trace):.3f})")

        z_raw = rec.get("z_ref_m")
        if z_raw is None or not math.isfinite(float(z_raw)):
            reasons.append("missing_z_ref_m")
        else:
            zf = float(z_raw)
            if zf < float(min_z_m) or zf > float(max_z_m):
                reasons.append(f"z_out_of_range({zf:.2f}m)")
        if str(rec.get("ref_source") or "") == "lidar_apd2":
            if lidar and lidar.get("ok") is False:
                reasons.append("lidar_not_ok")
            rms_mm = lidar.get("plane_rms_mm")
            if rms_mm is not None and math.isfinite(float(rms_mm)) and float(rms_mm) > float(max_lidar_rms_mm):
                reasons.append(f"high_lidar_rms({float(rms_mm):.1f}mm)")

        circ = rec.get("circle") if isinstance(rec.get("circle"), dict) else {}
        cx = circ.get("cx")
        if cx is None or not math.isfinite(float(cx)):
            reasons.append("missing_cx")
        disps = rec.get("disparities") if isinstance(rec.get("disparities"), dict) else {}
        for est in required_estimators:
            dv = disps.get(est)
            if dv is None or not math.isfinite(float(dv)):
                reasons.append(f"missing_{est}")

        if reasons:
            dropped.append({"id": sid, "z_ref_m": rec.get("z_ref_m"), "reasons": reasons})
        else:
            kept.append(rec)
    return kept, dropped


def _horiz_params_for_estimator(template: dict[str, Any], est_name: str) -> tuple[float, float, float, str]:
    sub = (template.get("all_estimators_lodo") or {}).get(est_name)
    src = sub if isinstance(sub, dict) else template
    ku = core._opt_finite_float(src, "k_u_per_px", core._opt_finite_float(template, "k_u_per_px", 0.0))
    ku2 = core._opt_finite_float(src, "k_u2_per_px2", core._opt_finite_float(template, "k_u2_per_px2", 0.0))
    u0 = core._opt_finite_float(src, "u0_px", core._opt_finite_float(template, "u0_px", 517.5))
    k_src = str(src.get("k_u_source") or "inherited_from_template")
    return ku, ku2, u0, k_src


def _extract_xyu(
    records: Sequence[dict[str, Any]],
    est_name: str,
    ku: float,
    ku2: float,
    u0: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    zs = np.array([float(r["z_ref_m"]) for r in records], dtype=np.float64)
    us = np.array([float(r["circle"]["cx"]) for r in records], dtype=np.float64)
    ds_raw = np.array([float(r["disparities"][est_name]) for r in records], dtype=np.float64)
    du = us - float(u0)
    ds_corr = ds_raw - (float(ku) * du + float(ku2) * du * du)
    return zs, ds_corr, us


def fit_pooled_far_slope(
    session_arrays: list[tuple[str, np.ndarray, np.ndarray]],
    *,
    far_min_z_m: float = 80.0,
    weight_power: float = 2.0,
) -> tuple[float, dict[str, float], dict[str, int]]:
    """Fit shared far-field slope A_far with per-session intercept nuisance (D_corr = A_far / Z + C_s)."""
    active: list[tuple[str, np.ndarray, np.ndarray]] = []
    counts: dict[str, int] = {}
    for sname, zs, d_corr in session_arrays:
        m = zs >= float(far_min_z_m)
        cnt = int(m.sum())
        counts[sname] = cnt
        if cnt >= 2:
            active.append((sname, zs[m], d_corr[m]))
    if not active:
        raise ValueError(f"No session has >=2 stations at z >= {far_min_z_m} m for pooled far-field slope")

    n_tot = sum(int(z.size) for _, z, _ in active)
    n_sess = len(active)
    x_mat = np.zeros((n_tot, 1 + n_sess), dtype=np.float64)
    y_vec = np.zeros(n_tot, dtype=np.float64)
    sqrt_w = np.zeros(n_tot, dtype=np.float64)
    row = 0
    for si, (_sname, zs, d_corr) in enumerate(active):
        k = int(zs.size)
        x_mat[row : row + k, 0] = 1.0 / zs
        x_mat[row : row + k, 1 + si] = 1.0
        y_vec[row : row + k] = d_corr
        sqrt_w[row : row + k] = np.power(zs, 0.5 * float(weight_power))
        row += k

    xw = x_mat * sqrt_w[:, None]
    if int(np.linalg.matrix_rank(xw)) < x_mat.shape[1]:
        raise ValueError("Pooled far-field design matrix is rank-deficient (insufficient z spread)")
    coef = np.linalg.lstsq(xw, y_vec * sqrt_w, rcond=None)[0]
    a_far = float(coef[0])
    if not math.isfinite(a_far) or a_far <= 1e-6:
        raise ValueError(f"Invalid pooled far-field slope A_far={a_far}")
    intercepts = {active[si][0]: float(coef[1 + si]) for si in range(n_sess)}
    return a_far, intercepts, counts


def build_wide_or_pooled_calib(
    *,
    wide_session_name: str,
    wide_records: Sequence[dict[str, Any]],
    far_sessions: list[tuple[str, Sequence[dict[str, Any]]]],
    template: dict[str, Any],
    model_type: str = "pwlin_invz",
    knots_z_m: Sequence[float] = (80.0, 55.0),
    far_min_z_m: float = 80.0,
    weight_power: float = 2.0,
    lodo_group_tol_m: float = 0.25,
    estimator: str = "blend_fftbp_jf49",
    blend_components: Sequence[str] = DEFAULT_ESTIMATORS,
    derived_note: str = "",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a frozen pwlin_invz or pooled linear_invz calibration JSON with leak-free grouped LODO."""
    if model_type not in ("pwlin_invz", "linear_invz"):
        raise ValueError(f"build_wide_or_pooled_calib supports pwlin_invz or linear_invz, got {model_type!r}")
    comps = [str(c) for c in blend_components]
    if not comps:
        raise ValueError("blend_components must be non-empty")
    if len(wide_records) < 4:
        raise ValueError(f"Need >=4 clean wide records, got {len(wide_records)}")

    # Ensure wide session itself participates in pooled far-field sessions (deduplicated by name)
    far_map: dict[str, list[dict[str, Any]]] = {wide_session_name: list(wide_records)}
    for sname, srecs in far_sessions:
        far_map[sname] = list(srecs)
    ordered_far_names = [wide_session_name] + [n for n in far_map if n != wide_session_name]

    # Collect optional extra estimators present across ALL wide records and ALL far sessions
    all_ests: list[str] = list(comps)
    for cand_e in ("D_2d_ecc", "D_esf_fixed"):
        if cand_e in all_ests:
            continue
        if all(
            all(
                (r.get("disparities") or {}).get(cand_e) is not None
                and math.isfinite(float((r.get("disparities") or {})[cand_e]))
                for r in far_map[sn]
            )
            for sn in ordered_far_names
        ):
            all_ests.append(cand_e)

    kz_clean = sorted({float(z) for z in knots_z_m}, reverse=True)
    knots_invz = [1.0 / zk for zk in kz_clean]
    use_pooled_far = len(ordered_far_names) >= 2

    all_submodels: dict[str, dict[str, Any]] = {}
    pool_summary: dict[str, Any] = {}
    per_est_lodo_errs: dict[str, np.ndarray] = {}

    for est_name in all_ests:
        ku, ku2, u0, k_src = _horiz_params_for_estimator(template, est_name)
        wide_zs, wide_dc, wide_us = _extract_xyu(wide_records, est_name, ku, ku2, u0)

        far_arrays_all: list[tuple[str, np.ndarray, np.ndarray]] = []
        for sname in ordered_far_names:
            zs_s, dc_s, _ = _extract_xyu(far_map[sname], est_name, ku, ku2, u0)
            far_arrays_all.append((sname, zs_s, dc_s))

        if model_type == "pwlin_invz":
            a_far: float | None = None
            far_counts: dict[str, int] = {}
            far_intercepts: dict[str, float] = {}
            if use_pooled_far:
                a_far, far_intercepts, far_counts = fit_pooled_far_slope(
                    far_arrays_all, far_min_z_m=far_min_z_m, weight_power=weight_power
                )
            sub = core.fit_pwlin_invz_submodel(
                wide_zs,
                wide_dc,
                us_px=None,
                k_u_fixed=0.0,
                k_u2_fixed=0.0,
                u0_px=u0,
                knots_z_m=kz_clean,
                weight_power=weight_power,
                fixed_far_slope=a_far,
                lodo_group_tol_m=lodo_group_tol_m,
            )
            sub["k_u_per_px"] = round(ku, 8)
            sub["k_u2_per_px2"] = round(ku2, 11)
            sub["k_u_source"] = k_src
            sub["u0_px"] = round(u0, 2)
            sub["far_slope_sessions"] = list(ordered_far_names) if use_pooled_far else [wide_session_name]
            sub["far_slope_min_z_m"] = float(far_min_z_m)

            # Recompute strictly cross-session depth-group held-out LODO:
            # exclude |z - z_target| <= lodo_group_tol_m from EVERY participating session!
            lodo_errs: list[float] = []
            inv_z_w = 1.0 / wide_zs
            sw_w = np.power(wide_zs, 0.5 * float(weight_power))
            for i in range(int(wide_zs.size)):
                z_tgt = float(wide_zs[i])
                keep_w = np.abs(wide_zs - z_tgt) > float(lodo_group_tol_m)
                try:
                    a_far_i: float | None = None
                    if use_pooled_far:
                        far_arr_i = [
                            (sname, zs_s[np.abs(zs_s - z_tgt) > float(lodo_group_tol_m)], dc_s[np.abs(zs_s - z_tgt) > float(lodo_group_tol_m)])
                            for sname, zs_s, dc_s in far_arrays_all
                        ]
                        a_far_i, _, _ = fit_pooled_far_slope(
                            far_arr_i, far_min_z_m=far_min_z_m, weight_power=weight_power
                        )
                    s_i, c0_i = core._solve_pwlin_hinge(
                        inv_z_w[keep_w], wide_dc[keep_w], sw_w[keep_w], knots_invz, fixed_far_slope=a_far_i
                    )
                    m_i = {
                        "model_type": "pwlin_invz",
                        "pw_knots_invz": knots_invz,
                        "pw_slopes_px_m": s_i,
                        "pw_c0_px": c0_i,
                    }
                    z_hat = core.invert_pwlin_invz_d(m_i, float(wide_dc[i]))
                    lodo_errs.append(float(z_hat - wide_zs[i]) if z_hat is not None else float("nan"))
                except Exception:
                    lodo_errs.append(float("nan"))
            la = np.asarray(lodo_errs, dtype=np.float64)
            lodo_ok = bool(la.size > 0 and np.all(np.isfinite(la)))
            sub["lodo_scope"] = "cross_session_depth_group"
            sub["lodo_valid"] = lodo_ok
            sub["lodo_rmse_m"] = round(float(np.sqrt(np.mean(la ** 2))), 4) if lodo_ok else None
            sub["lodo_mae_m"] = round(float(np.mean(np.abs(la))), 4) if lodo_ok else None
            sub["lodo_max_abs_m"] = round(float(np.max(np.abs(la))), 4) if lodo_ok else None
            sub["lodo_errs_m"] = [round(float(e), 4) if math.isfinite(e) else None for e in la]
            per_est_lodo_errs[est_name] = la
            all_submodels[est_name] = sub
            pool_summary[est_name] = {
                "A_far_px_m": sub["A_px_m"],
                "pw_slopes_px_m": sub["pw_slopes_px_m"],
                "pw_c0_px": sub["pw_c0_px"],
                "far_counts": far_counts,
                "far_intercepts": {k: round(v, 6) for k, v in far_intercepts.items()},
                "lodo_mae_m": sub["lodo_mae_m"],
                "lodo_rmse_m": sub["lodo_rmse_m"],
                "lodo_max_abs_m": sub["lodo_max_abs_m"],
            }
        else:
            # Pure far-field linear_invz using pooled far slope + wide_session far-field intercept
            a_far_lin, far_intercepts, far_counts = fit_pooled_far_slope(
                far_arrays_all, far_min_z_m=far_min_z_m, weight_power=weight_power
            )
            m_far_w = wide_zs >= float(far_min_z_m)
            zs_fw = wide_zs[m_far_w]
            dc_fw = wide_dc[m_far_w]
            w_fw = np.power(zs_fw, float(weight_power))
            c_fw = float(np.sum(w_fw * (dc_fw - a_far_lin / zs_fw)) / np.sum(w_fw))
            pred_d = a_far_lin / zs_fw + c_fw
            r2 = 1.0 - float(np.sum((dc_fw - pred_d) ** 2) / max(np.sum((dc_fw - dc_fw.mean()) ** 2), 1e-12))

            lodo_errs_lin: list[float] = []
            for i in range(int(zs_fw.size)):
                z_tgt = float(zs_fw[i])
                keep_f = np.abs(zs_fw - z_tgt) > float(lodo_group_tol_m)
                try:
                    far_arr_i = [
                        (sname, zs_s[np.abs(zs_s - z_tgt) > float(lodo_group_tol_m)], dc_s[np.abs(zs_s - z_tgt) > float(lodo_group_tol_m)])
                        for sname, zs_s, dc_s in far_arrays_all
                    ]
                    a_i, _, _ = fit_pooled_far_slope(far_arr_i, far_min_z_m=far_min_z_m, weight_power=weight_power)
                    w_i = np.power(zs_fw[keep_f], float(weight_power))
                    c_i = float(np.sum(w_i * (dc_fw[keep_f] - a_i / zs_fw[keep_f])) / np.sum(w_i))
                    z_hat = a_i / (float(dc_fw[i]) - c_i)
                    lodo_errs_lin.append(float(z_hat - zs_fw[i]))
                except Exception:
                    lodo_errs_lin.append(float("nan"))
            la_lin = np.asarray(lodo_errs_lin, dtype=np.float64)
            lodo_ok_lin = bool(la_lin.size > 0 and np.all(np.isfinite(la_lin)))
            sub_lin = {
                "n": int(zs_fw.size),
                "weight_power": float(weight_power),
                "model_type": "linear_invz",
                "lodo_group_tol_m": float(lodo_group_tol_m),
                "lodo_scope": "cross_session_depth_group",
                "A_px_m": round(a_far_lin, 6),
                "C_px": round(c_fw, 8),
                "p2": None,
                "p1": None,
                "p0": None,
                "far_slope_sessions": list(ordered_far_names),
                "far_slope_min_z_m": float(far_min_z_m),
                "k_u_per_px": round(ku, 8),
                "k_u2_per_px2": round(ku2, 11),
                "k_u_source": k_src,
                "u0_px": round(u0, 2),
                "r2": round(r2, 6),
                "lodo_valid": lodo_ok_lin,
                "lodo_rmse_m": round(float(np.sqrt(np.mean(la_lin ** 2))), 4) if lodo_ok_lin else None,
                "lodo_mae_m": round(float(np.mean(np.abs(la_lin))), 4) if lodo_ok_lin else None,
                "lodo_max_abs_m": round(float(np.max(np.abs(la_lin))), 4) if lodo_ok_lin else None,
                "lodo_errs_m": [round(float(e), 4) if math.isfinite(e) else None for e in la_lin],
            }
            per_est_lodo_errs[est_name] = la_lin
            all_submodels[est_name] = sub_lin
            pool_summary[est_name] = {
                "A_far_px_m": sub_lin["A_px_m"],
                "C_px": sub_lin["C_px"],
                "far_counts": far_counts,
                "far_intercepts": {k: round(v, 6) for k, v in far_intercepts.items()},
                "lodo_mae_m": sub_lin["lodo_mae_m"],
                "lodo_rmse_m": sub_lin["lodo_rmse_m"],
                "lodo_max_abs_m": sub_lin["lodo_max_abs_m"],
            }

    # Blend LODO summary across blend_components
    comp_lodo = [per_est_lodo_errs[c] for c in comps]
    blend_lodo_valid = all(arr.size > 0 and np.all(np.isfinite(arr)) for arr in comp_lodo)
    if blend_lodo_valid:
        blend_err = np.mean(np.vstack(comp_lodo), axis=0)
        lodo_summary = {
            "n": int(blend_err.size),
            "lodo_scope": "cross_session_depth_group",
            "lodo_valid": True,
            "lodo_mae_m": round(float(np.mean(np.abs(blend_err))), 4),
            "lodo_rmse_m": round(float(np.sqrt(np.mean(blend_err ** 2))), 4),
            "lodo_max_abs_m": round(float(np.max(np.abs(blend_err))), 4),
            "lodo_errs_m": [round(float(e), 4) for e in blend_err],
        }
    else:
        lodo_summary = {
            "n": int(comp_lodo[0].size) if comp_lodo else 0,
            "lodo_valid": False,
            "lodo_mae_m": None,
            "lodo_rmse_m": None,
            "lodo_max_abs_m": None,
            "lodo_errs_m": [],
        }

    # Compute overall calibrated z range across participating stations
    all_zs_used: list[float] = []
    if model_type == "pwlin_invz":
        all_zs_used.extend(float(r["z_ref_m"]) for r in wide_records)
        for sname in ordered_far_names[1:]:
            all_zs_used.extend(float(r["z_ref_m"]) for r in far_map[sname] if float(r["z_ref_m"]) >= float(far_min_z_m))
    else:
        for sname in ordered_far_names:
            all_zs_used.extend(float(r["z_ref_m"]) for r in far_map[sname] if float(r["z_ref_m"]) >= float(far_min_z_m))
    z_range_m = [round(min(all_zs_used), 2), round(max(all_zs_used), 2)]

    primary_sub = all_submodels[comps[0]]
    calib: dict[str, Any] = {
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "camera_sn": template.get("camera_sn", "CFR24070002"),
        "mla": template.get("mla", "9x9"),
        "flip180": bool(template.get("flip180", False)),
        "exp_ms": int(template.get("exp_ms", 30)),
        "black_level": float(template.get("black_level", 94.5)),
        "gain_db": float(template.get("gain_db", 0.0)),
        "centers_path": template.get("centers_path"),
        "dark_path": template.get("dark_path"),
        "white_path": template.get("white_path"),
        "estimator": estimator,
        "blend_components": list(comps),
        "model_type": model_type,
        "A_px_m": primary_sub["A_px_m"],
        "C_px": primary_sub["C_px"],
        "p2": None,
        "p1": None,
        "p0": None,
        "k_u_per_px": primary_sub["k_u_per_px"],
        "k_u2_per_px2": primary_sub["k_u2_per_px2"],
        "u0_px": primary_sub["u0_px"],
        "k_v_per_px": template.get("k_v_per_px", 0.0),
        "calib_station_ids": [str(r.get("id")) for r in wide_records],
        "far_slope_sessions": list(ordered_far_names),
        "horiz_station_ids": list(template.get("horiz_station_ids") or []),
        "z_range_m": z_range_m,
        "lodo_summary": lodo_summary,
        "all_estimators_lodo": all_submodels,
        "derived_from_session": wide_session_name,
        "derived_note": derived_note
        or (
            f"Continuous 3-piece monotone linear D(1/Z) (knots={kz_clean} m) with pooled far-field slope "
            f"(z>={far_min_z_m:.0f} m across {ordered_far_names})"
            if model_type == "pwlin_invz"
            else f"Pooled far-field linear_invz (z>={far_min_z_m:.0f} m across {ordered_far_names})"
        ),
    }
    if model_type == "pwlin_invz":
        for k in ("pw_knots_z_m", "pw_knots_invz", "pw_slopes_px_m", "pw_c0_px"):
            calib[k] = primary_sub[k]

    # Strict validation + monotonicity / round-trip verification across entire range
    core.validate_calib_model(calib)
    for cname in comps:
        ok_m, err_m = anz._verify_model_monotonic(
            all_submodels[cname],
            z_anchor_m=0.5 * (z_range_m[0] + z_range_m[1]),
            z_range_m=z_range_m,
        )
        if not ok_m:
            raise ValueError(f"Built calibration failed monotonicity verification ({cname}): {err_m}")

    report = {
        "model_type": model_type,
        "estimator": estimator,
        "blend_components": list(comps),
        "wide_session": wide_session_name,
        "far_slope_sessions": list(ordered_far_names),
        "z_range_m": z_range_m,
        "knots_z_m": kz_clean if model_type == "pwlin_invz" else None,
        "blend_lodo_summary": lodo_summary,
        "per_estimator": pool_summary,
    }
    return calib, report


def evaluate_anchored_on_session(
    base_calib: dict[str, Any],
    records: Sequence[dict[str, Any]],
    *,
    anchor_z_window_m: tuple[float, float] = (95.5, 96.8),
) -> dict[str, Any]:
    """Simulate zero-point anchoring on stations inside anchor_z_window_m and score full session."""
    anc_recs = [r for r in records if anchor_z_window_m[0] <= float(r["z_ref_m"]) <= anchor_z_window_m[1]]
    if len(anc_recs) < 2:
        return {"ok": False, "reason": f"too_few_anchor_records({len(anc_recs)})"}
    res_anc = anz.compute_anchored_calib(
        base_calib,
        anc_recs,
        min_valid_shots=min(3, len(anc_recs)),
        max_std_mpx=5.0,
        max_ptp_mpx=15.0,
        verify_asset_paths=False,
    )
    if not res_anc["ok"]:
        return {"ok": False, "reason": res_anc["reason"]}
    cal_a = res_anc["calib"]
    errs: list[float] = []
    per_rec: list[dict[str, Any]] = []
    for r in records:
        z_hat, _ = core.predict_depth_m(cal_a, r["disparities"], float(r["circle"]["cx"]))
        if z_hat is None:
            return {"ok": False, "reason": f"predict_none({r.get('id')})"}
        err = float(z_hat) - float(r["z_ref_m"])
        errs.append(err)
        per_rec.append({"id": r.get("id"), "z_ref_m": round(float(r["z_ref_m"]), 3), "err_m": round(err, 4)})
    ea = np.asarray(errs, dtype=np.float64)
    return {
        "ok": True,
        "n": int(ea.size),
        "n_anchor": len(anc_recs),
        "mae_m": round(float(np.mean(np.abs(ea))), 4),
        "rmse_m": round(float(np.sqrt(np.mean(ea ** 2))), 4),
        "max_abs_m": round(float(np.max(np.abs(ea))), 4),
        "bias_m": round(float(np.mean(ea)), 4),
        "per_record": per_rec,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build frozen pwlin_invz or pooled linear_invz calibration JSON.")
    ap.add_argument("--dataset-json", type=str, default="", help="Consolidated multi-session dataset JSON.")
    ap.add_argument("--wide-session", type=str, default="demo_30m", help="Primary wide-range session key or label.")
    ap.add_argument("--far-sessions", nargs="*", default=[], help="Extra far-field session keys inside --dataset-json.")
    ap.add_argument("--wide-records", type=str, default="", help="Direct path to wide-range records.json or dir.")
    ap.add_argument("--far-records", nargs="*", default=[], help="Extra far-field records.json paths or dirs.")
    ap.add_argument("--base-template", type=str, default="", help="Template calib JSON file for assets & k_u/k_u2.")
    ap.add_argument("--template-key", type=str, default="old_lin_80_107", help="Template key in --dataset-json['calibs'].")
    ap.add_argument("--model-type", choices=("pwlin_invz", "linear_invz"), default="pwlin_invz")
    ap.add_argument("--knots-z-m", nargs="+", type=float, default=[80.0, 55.0])
    ap.add_argument("--far-min-z-m", type=float, default=80.0)
    ap.add_argument("--min-z-m", type=float, default=30.0)
    ap.add_argument("--max-z-m", type=float, default=115.0)
    ap.add_argument("--min-cc-trace", type=float, default=0.985, help="Drop pedestrian-tail stations below this cc (<=0 disables).")
    ap.add_argument("--weight-power", type=float, default=2.0)
    ap.add_argument("--lodo-group-tol-m", type=float, default=0.25)
    ap.add_argument("--note", type=str, default="")
    ap.add_argument("--out-calib", type=str, required=True)
    ap.add_argument("--out-report", type=str, default="")
    args = ap.parse_args(argv)

    min_cc_val = float(args.min_cc_trace) if float(args.min_cc_trace) > 0.0 else None

    if args.dataset_json:
        ds = json.loads(pathlib.Path(args.dataset_json).read_text(encoding="utf-8-sig"))
        sessions_map = ds.get("sessions") or {}
        if args.wide_session not in sessions_map:
            raise SystemExit(f"wide_session {args.wide_session!r} not in {sorted(sessions_map)}")
        raw_wide = sessions_map[args.wide_session]
        wide_raw_recs = raw_wide if isinstance(raw_wide, list) else raw_wide.get("records", [])
        far_raw_list: list[tuple[str, list[dict[str, Any]]]] = []
        for fn in args.far_sessions:
            if fn not in sessions_map:
                raise SystemExit(f"far_session {fn!r} not in {sorted(sessions_map)}")
            rw = sessions_map[fn]
            far_raw_list.append((fn, rw if isinstance(rw, list) else rw.get("records", [])))
        if args.base_template:
            template = json.loads(pathlib.Path(args.base_template).read_text(encoding="utf-8-sig"))
        else:
            template = (ds.get("calibs") or {})[args.template_key]
    else:
        if not args.wide_records or not args.base_template:
            raise SystemExit("Provide either --dataset-json or both --wide-records and --base-template")
        wide_raw_recs = _load_records_from_path(pathlib.Path(args.wide_records))
        far_raw_list = []
        for fp in args.far_records:
            p = pathlib.Path(fp)
            sname = p.parent.name if p.is_file() else p.name
            far_raw_list.append((sname, _load_records_from_path(p)))
        template = json.loads(pathlib.Path(args.base_template).read_text(encoding="utf-8-sig"))

    comps = list(template.get("blend_components") or DEFAULT_ESTIMATORS)
    est_name = str(template.get("estimator") or "blend_fftbp_jf49")

    wide_clean, wide_drop = filter_clean_records(
        wide_raw_recs,
        comps,
        min_z_m=args.min_z_m,
        max_z_m=args.max_z_m,
        min_cc_trace=min_cc_val,
    )
    far_clean_list: list[tuple[str, list[dict[str, Any]]]] = []
    far_drops: dict[str, list[dict[str, Any]]] = {}
    for sname, srecs in far_raw_list:
        sc, sd = filter_clean_records(
            srecs,
            comps,
            min_z_m=args.far_min_z_m,
            max_z_m=args.max_z_m,
            min_cc_trace=min_cc_val,
        )
        far_clean_list.append((sname, sc))
        far_drops[sname] = sd

    calib, report = build_wide_or_pooled_calib(
        wide_session_name=args.wide_session,
        wide_records=wide_clean,
        far_sessions=far_clean_list,
        template=template,
        model_type=args.model_type,
        knots_z_m=args.knots_z_m,
        far_min_z_m=args.far_min_z_m,
        weight_power=args.weight_power,
        lodo_group_tol_m=args.lodo_group_tol_m,
        estimator=est_name,
        blend_components=comps,
        derived_note=args.note,
    )
    report["wide_kept"] = len(wide_clean)
    report["wide_dropped"] = wide_drop
    report["far_dropped"] = far_drops

    _atomic_write_json(pathlib.Path(args.out_calib), calib)
    if args.out_report:
        _atomic_write_json(pathlib.Path(args.out_report), report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
