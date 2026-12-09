"""Fit & freeze 9x9 Board 1 depth calibration JSON from a captured Viewer session (with exact LODO audit).

Reads a Viewer session directory (records.json + pos_*/meta.json),
evaluates all 7 single estimators (D_fft_bp_45v, D_jf49, D_esf_fixed, D_2d_ecc,
D_esf_cent, D_lsf_peak, D_disk_cent) and 50/50 depth blends via Leave-One-Depth-Group-Out
(LODO, default +/-0.5 m grouping to prevent repeat-station leakage),
optionally estimates horizontal k_u / k_u2 from fixed-distance stations (--horiz-ids) or --horiz-json,
writes calib_9x9_b1_frozen.json, and optionally hot-reloads it into the live Viewer.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import pathlib
import sys
import urllib.request
from typing import Any

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if not (_HERE / "lf_common").is_dir():
    _REPO = _HERE.parent.parent
    if (_REPO / "lf_common").is_dir() and str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))

import b1_9x9_core as core  # noqa: E402
from lf_common.capture_store import resolve_topic_asset  # noqa: E402
from lf_common.io import write_json_atomic  # noqa: E402


ESTIMATORS = ("D_fft_bp_45v", "D_jf49", "D_esf_fixed", "D_2d_ecc", "D_esf_cent", "D_lsf_peak", "D_disk_cent")
BLEND_SPECS: dict[str, tuple[str, str]] = {
    "blend_fftbp_jf49": ("D_fft_bp_45v", "D_jf49"),
    "blend_esf_jf49": ("D_jf49", "D_esf_fixed"),
}
BLEND_ESTIMATOR = "blend_esf_jf49"
BLEND_COMPONENTS = ("D_jf49", "D_esf_fixed")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit frozen 9x9 B1 ranging calibration with LODO audit")
    ap.add_argument("session_dir", type=str, help="Viewer session directory containing records.json")
    ap.add_argument("--out", type=str, default="", help="Output frozen calib JSON path")
    ap.add_argument("--estimator", type=str, default="auto", choices=("auto",) + ESTIMATORS + tuple(BLEND_SPECS.keys()))
    ap.add_argument("--calib-ids", type=str, default="", help="Comma-separated station IDs for distance fit (default: all valid excluding --horiz-ids and --exclude-ids)")
    ap.add_argument("--horiz-ids", type=str, default="", help="Comma-separated station IDs at fixed distance (L/C/R) to fit horizontal slope k_u")
    ap.add_argument("--horiz-json", type=str, default="", help="Optional precomputed horiz_fov_5pt_paired_white.json path")
    ap.add_argument("--horiz-deg", type=int, default=1, choices=(1, 2), help="Polynomial degree for horizontal correction (1=linear k_u, 2=quadratic k_u+k_u2)")
    ap.add_argument("--exclude-ids", type=str, default="", help="Comma-separated station IDs to exclude")
    ap.add_argument("--u0", type=float, default=512.0, help="Reference horizontal center pixel u0")
    ap.add_argument("--weight-power", type=float, default=2.0, help="Depth-weighting exponent w = z^p (2.0 = depth-error optimal)")
    ap.add_argument("--model-type", type=str, default="linear_invz", choices=("linear_invz", "quad_invz"))
    ap.add_argument("--lodo-group-tol", type=float, default=0.5, help="Hold out repeat stations within +/-tol m during LODO (0 = row-wise)")
    ap.add_argument("--reload-url", type=str, default="", help="Optional Viewer base URL (e.g. http://127.0.0.1:8768) to hot-reload frozen calib")
    args = ap.parse_args()

    sdir = pathlib.Path(args.session_dir)
    recs_path = resolve_topic_asset(
        sdir / "records.json",
        sdir / "analysis" / "b1_campaign" / "records.json",
    )
    recs = json.loads(recs_path.read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in recs}

    horiz_set = {s.strip() for s in args.horiz_ids.split(",") if s.strip()}
    excl_set = {s.strip() for s in args.exclude_ids.split(",") if s.strip()}
    if args.calib_ids.strip():
        calib_ids = [s.strip() for s in args.calib_ids.split(",") if s.strip()]
    else:
        calib_ids = [
            r["id"]
            for r in recs
            if r["id"] not in horiz_set
            and r["id"] not in excl_set
            and r.get("lf_ok")
            and r.get("z_ref_m") is not None
            and not r.get("occluded")
            and int(r.get("roi_sat_px", 0)) == 0
        ]

    if len(calib_ids) < 3:
        raise SystemExit(f"Need >= 3 clean calibration stations, found {len(calib_ids)}: {calib_ids}")

    # Optional horizontal k_u / k_u2 fit from precomputed JSON or fixed-distance L/C/R stations
    ku_by_est: dict[str, float] = {e: 0.0 for e in ESTIMATORS}
    ku2_by_est: dict[str, float] = {e: 0.0 for e in ESTIMATORS}
    ku_src_by_est: dict[str, str] = {e: "zero" for e in ESTIMATORS}
    if args.horiz_json and pathlib.Path(args.horiz_json).is_file():
        hj = json.loads(pathlib.Path(args.horiz_json).read_text(encoding="utf-8"))
        est_map = hj.get("estimators", {})
        req_keys = ("deg2_ku", "deg2_ku2") if int(args.horiz_deg) == 2 else ("deg1_ku",)

        def _valid_horiz_entry(ee: Any) -> bool:
            if not isinstance(ee, dict):
                return False
            for rk in req_keys:
                if rk not in ee or ee[rk] is None:
                    return False
                try:
                    if not math.isfinite(float(ee[rk])):
                        return False
                except (TypeError, ValueError):
                    return False
            return True

        fallback_e = est_map.get("D_2d_ecc") if _valid_horiz_entry(est_map.get("D_2d_ecc")) else None
        missing_own: list[str] = []
        for e in ESTIMATORS:
            has_own = _valid_horiz_entry(est_map.get(e))
            ee = est_map[e] if has_own else fallback_e
            if ee is not None:
                if int(args.horiz_deg) == 2:
                    ku_by_est[e] = float(ee["deg2_ku"])
                    ku2_by_est[e] = float(ee["deg2_ku2"])
                else:
                    ku_by_est[e] = float(ee["deg1_ku"])
                ku_src_by_est[e] = "own" if has_own else "fallback_D_2d_ecc"
                if not has_own:
                    missing_own.append(e)
            else:
                ku_src_by_est[e] = "zero_incomplete"
                missing_own.append(e)
        print(f"Loaded horizontal poly(deg={args.horiz_deg}) from {args.horiz_json}:")
        if missing_own:
            print(f"  [WARN] Missing complete deg={args.horiz_deg} horizontal k_u fields in {args.horiz_json} for {missing_own}.")
        for e in ESTIMATORS:
            src_note = "" if ku_src_by_est[e] == "own" else f" ({ku_src_by_est[e]})"
            print(f"  {e:14s}: k_u = {ku_by_est[e]:+.7f} /vpx,  k_u2 = {ku2_by_est[e]:+.3e} /vpx^2{src_note}")
    elif len(horiz_set) >= 2:
        h_recs = [by_id[i] for i in sorted(horiz_set) if i in by_id and by_id[i].get("lf_ok")]
        us_h = np.array([float(r["circle"]["cx"]) for r in h_recs], dtype=np.float64)
        deg = min(int(args.horiz_deg), len(h_recs) - 1)
        for e in ESTIMATORS:
            ds_h = [r["disparities"].get(e) for r in h_recs]
            if all(v is not None and math.isfinite(float(v)) for v in ds_h):
                p = np.polyfit(us_h - args.u0, np.array(ds_h, dtype=np.float64), deg)
                if deg == 2:
                    ku2_by_est[e] = float(p[0])
                    ku_by_est[e] = float(p[1])
                else:
                    ku_by_est[e] = float(p[0])
                ku_src_by_est[e] = "session_horiz_ids"
        print(f"Horizontal poly(deg={deg}) from {sorted(horiz_set)} (u span {us_h.min():.1f}..{us_h.max():.1f} px):")
        for e in ESTIMATORS:
            print(f"  {e:14s}: k_u = {ku_by_est[e]:+.7f} /vpx,  k_u2 = {ku2_by_est[e]:+.3e} /vpx^2")

    c_recs = [by_id[i] for i in calib_ids]
    zs = np.array([float(r["z_ref_m"]) for r in c_recs], dtype=np.float64)
    us = np.array([float(r["circle"]["cx"]) for r in c_recs], dtype=np.float64)

    print(f"\n=== Calibration LODO Summary ({len(c_recs)} stations, Z={zs.min():.2f}..{zs.max():.2f} m) ===")
    fits: dict[str, dict[str, Any]] = {}
    for e in ESTIMATORS:
        ds = [r["disparities"].get(e) for r in c_recs]
        if not all(v is not None and math.isfinite(float(v)) for v in ds):
            print(f"  {e:12s}: INCOMPLETE")
            continue
        ds_arr = np.array(ds, dtype=np.float64)
        du_arr = us - float(args.u0)
        d_corr = ds_arr - (ku_by_est[e] * du_arr + ku2_by_est[e] * du_arr * du_arr)
        invz = 1.0 / zs
        w_vec = zs ** float(args.weight_power)
        X1 = np.column_stack([invz, np.ones_like(invz)])
        A_w, C_w = np.linalg.lstsq(X1 * w_vec[:, None], d_corr * w_vec, rcond=None)[0]
        X2 = np.column_stack([d_corr ** 2, d_corr, np.ones_like(d_corr)])
        q_coef = np.linalg.lstsq(X2 * w_vec[:, None], invz * w_vec, rcond=None)[0]
        r2 = 1.0 - float(np.sum((d_corr - (A_w * invz + C_w)) ** 2) / max(np.sum((d_corr - d_corr.mean()) ** 2), 1e-12))
        tol = max(0.0, float(args.lodo_group_tol))
        min_train = 3 if args.model_type == "quad_invz" else 2
        lodo_errs = []
        for i in range(len(zs)):
            if tol > 0.0:
                m = np.abs(zs - zs[i]) > tol
            else:
                m = np.arange(len(zs)) != i
            if int(np.sum(m)) < min_train:
                lodo_errs.append(float("nan"))
                continue
            wi = zs[m] ** float(args.weight_power)
            if args.model_type == "quad_invz":
                qi = np.linalg.lstsq(X2[m] * wi[:, None], invz[m] * wi, rcond=None)[0]
                iv_hat = float(X2[i] @ qi)
                z_hat = (1.0 / iv_hat) if (math.isfinite(iv_hat) and iv_hat > 1e-4) else float("nan")
            else:
                ci = np.linalg.lstsq(X1[m] * wi[:, None], d_corr[m] * wi, rcond=None)[0]
                denom = float(d_corr[i] - ci[1])
                z_hat = float(ci[0] / denom) if abs(denom) > 1e-6 else float("nan")
            if not math.isfinite(z_hat) or z_hat <= 0.5 or z_hat > 500.0:
                z_hat = float("nan")
            lodo_errs.append(z_hat - float(zs[i]))
        la = np.array(lodo_errs, dtype=np.float64)
        lodo_ok = bool(np.all(np.isfinite(la)))
        fit = {
            "n": int(len(zs)),
            "weight_power": float(args.weight_power),
            "model_type": str(args.model_type),
            "lodo_group_tol_m": round(tol, 4),
            "A_px_m": round(float(A_w), 4),
            "C_px": round(float(C_w), 6),
            "p2": round(float(q_coef[0]), 8),
            "p1": round(float(q_coef[1]), 8),
            "p0": round(float(q_coef[2]), 8),
            "k_u_per_px": round(float(ku_by_est[e]), 8),
            "k_u2_per_px2": round(float(ku2_by_est[e]), 11),
            "k_u_source": ku_src_by_est[e],
            "u0_px": round(float(args.u0), 2),
            "r2": round(r2, 6),
            "lodo_valid": lodo_ok,
            "lodo_rmse_m": round(float(np.sqrt(np.mean(la ** 2))), 4) if lodo_ok else None,
            "lodo_mae_m": round(float(np.mean(np.abs(la))), 4) if lodo_ok else None,
            "lodo_max_abs_m": round(float(np.max(np.abs(la))), 4) if lodo_ok else None,
            "lodo_errs_m": [round(float(err_v), 4) if math.isfinite(err_v) else None for err_v in la],
        }
        fits[e] = fit
        rmse_s = f"{fit['lodo_rmse_m']:.3f} m" if fit["lodo_rmse_m"] is not None else "INVALID"
        mae_s = f"{fit['lodo_mae_m']:.3f} m" if fit["lodo_mae_m"] is not None else "INVALID"
        max_s = f"{fit['lodo_max_abs_m']:.3f} m" if fit["lodo_max_abs_m"] is not None else "INVALID"
        print(
            f"  {e:14s}: A={fit['A_px_m']:+8.3f}  C={fit['C_px']:+.6f}  k_u={fit['k_u_per_px']:+.2e}  k_u2={fit['k_u2_per_px2']:+.2e}  "
            f"R2={fit['r2']:.6f}  LODO_RMSE={rmse_s}  MAE={mae_s}  MAX={max_s}"
        )

    if not fits:
        raise SystemExit("No valid estimator fit succeeded.")

    # Optional leak-free LODO evaluation for 50/50 depth blends
    for bname, bcomps in BLEND_SPECS.items():
        if all(c in fits and fits[c].get("lodo_valid") for c in bcomps):
            e1 = np.asarray(fits[bcomps[0]]["lodo_errs_m"], dtype=np.float64)
            e2 = np.asarray(fits[bcomps[1]]["lodo_errs_m"], dtype=np.float64)
            eb = 0.5 * (e1 + e2)
            base_f = fits[bcomps[0]]
            fits[bname] = {
                "n": int(len(zs)),
                "weight_power": float(args.weight_power),
                "model_type": str(args.model_type),
                "blend_components": list(bcomps),
                "A_px_m": base_f["A_px_m"],
                "C_px": base_f["C_px"],
                "p2": base_f["p2"],
                "p1": base_f["p1"],
                "p0": base_f["p0"],
                "k_u_per_px": base_f["k_u_per_px"],
                "k_u2_per_px2": base_f["k_u2_per_px2"],
                "u0_px": base_f["u0_px"],
                "r2": round(0.5 * (base_f["r2"] + fits[bcomps[1]]["r2"]), 6),
                "lodo_valid": bool(np.all(np.isfinite(eb))),
                "lodo_rmse_m": round(float(np.sqrt(np.mean(eb ** 2))), 4) if np.all(np.isfinite(eb)) else None,
                "lodo_mae_m": round(float(np.mean(np.abs(eb))), 4) if np.all(np.isfinite(eb)) else None,
                "lodo_max_abs_m": round(float(np.max(np.abs(eb))), 4) if np.all(np.isfinite(eb)) else None,
                "lodo_errs_m": [round(float(err_v), 4) if math.isfinite(err_v) else None for err_v in eb],
            }
            bf = fits[bname]
            print(
                f"  {bname:16s}: (50/50 {'+'.join(bcomps)})  "
                f"LODO_RMSE={bf['lodo_rmse_m']:.3f} m  MAE={bf['lodo_mae_m']:.3f} m  MAX={bf['lodo_max_abs_m']:.3f} m"
            )

    if args.estimator == "auto":
        single_keys = [k for k in ESTIMATORS if k in fits and fits[k].get("lodo_rmse_m") is not None]
        if not single_keys:
            raise SystemExit("No estimator produced valid finite LODO folds across all stations.")
        best_est = min(single_keys, key=lambda k: fits[k]["lodo_rmse_m"])
    else:
        if args.estimator not in fits or fits[args.estimator].get("lodo_rmse_m") is None:
            raise SystemExit(f"Requested estimator {args.estimator!r} incomplete or failed LODO validation; valid={sorted(k for k, v in fits.items() if v.get('lodo_rmse_m') is not None)}")
        best_est = args.estimator
    chosen = fits[best_est]

    # Collect optical asset paths from last calibration record / session
    ref_r = c_recs[-1]
    w_path = resolve_topic_asset(
        sdir / "white_paired" / "white_net_f32.npy",
        sdir / "analysis" / "refs" / "white_net_f32.npy",
    )
    c_path = resolve_topic_asset(
        sdir / "white_paired" / "mla_centers_refined.npy",
        sdir / "analysis" / "refs" / "mla_centers_refined.npy",
    )
    default_centers_fallback = resolve_topic_asset(
        sdir / "analysis" / "refs" / "mla_centers_9x9_20261201.npy",
        r"D:\20261201_m9_4f_100m_b1\analysis\refs\mla_centers_9x9_20261201.npy",
        r"D:\20261201\_4f_bringup\mla_centers_9x9_20261201.npy",
    )
    default_dark_fallback = resolve_topic_asset(
        r"D:\20261201_m9_dark_pla_cap\analysis\bare\masters",
        r"D:\20261201\dark_9x9_pla_cap_20261201_155755_CFR24070002\masters",
    )
    raw_dark_src = ref_r.get("dark_src")
    if isinstance(raw_dark_src, str) and pathlib.Path(raw_dark_src).exists():
        resolved_dark = raw_dark_src
    else:
        resolved_dark = str(default_dark_fallback)
    calib_obj = {
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "camera_sn": "CFR24070002",
        "mla": "9x9",
        "flip180": False,
        "exp_ms": int(ref_r.get("exp_ms", 30)),
        "black_level": 80.0,
        "gain_db": 0.0,
        "centers_path": str(c_path) if c_path.is_file() else str(default_centers_fallback),
        "dark_path": resolved_dark,
        "white_path": str(w_path) if w_path.is_file() else str(ref_r.get("white_src", "")),
        "estimator": best_est,
        "blend_components": list(BLEND_SPECS[best_est]) if best_est in BLEND_SPECS else None,
        "model_type": chosen["model_type"],
        "A_px_m": chosen["A_px_m"],
        "C_px": chosen["C_px"],
        "p2": chosen["p2"],
        "p1": chosen["p1"],
        "p0": chosen["p0"],
        "k_u_per_px": chosen["k_u_per_px"],
        "k_u2_per_px2": chosen["k_u2_per_px2"],
        "u0_px": chosen["u0_px"],
        "k_v_per_px": 0.0,
        "calib_station_ids": calib_ids,
        "horiz_station_ids": sorted(horiz_set),
        "z_range_m": [round(float(zs.min()), 3), round(float(zs.max()), 3)],
        "lodo_summary": chosen,
        "all_estimators_lodo": fits,
    }

    if args.out:
        out_path = pathlib.Path(args.out)
    elif (sdir / "analysis" / "b1_campaign").is_dir():
        out_path = sdir / "analysis" / "b1_campaign" / "calib_9x9_b1_frozen.json"
    else:
        out_path = sdir / "calib_9x9_b1_frozen.json"
    write_json_atomic(out_path, calib_obj, allow_nan=False)
    print(f"\nFROZEN CALIB SAVED: {out_path} (estimator={best_est}, LODO_RMSE={chosen['lodo_rmse_m']:.3f} m)")

    if args.reload_url:
        req = urllib.request.Request(
            args.reload_url.rstrip("/") + "/api/reload_calib",
            data=json.dumps({"calib_path": str(out_path)}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            print("VIEWER RELOAD:", resp.read().decode("utf-8"))


if __name__ == "__main__":
    main()
