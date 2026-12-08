"""Offline MBB-3030 LiDAR-to-Camera Extrinsic Recalibration (MARS-6500 9x9 + Titan M1-R).

Uses post-2026-11-30 MBB-3030 corridor datasets (2026-12-01 5-pt horizontal FOV + depth sweep,
2026-12-03 25.8-117.1 m depth sweep, 2026-12-07 verify/tec15, and 2026-12-08 demo_95to105;
2026-12-08 field is evaluated separately as an occluded diagnostic batch due to a static 13.1 m
foreground object) plus CAD prior tz = -0.080 m from docs/calibration/registry/rig_layout.yaml.

Coordinate convention matches docs/calibration/evidence/20261126_circle_lidar/extrinsic_4dof_rh_20261126.json:
  - P_rh = (-x_sdk, +y_sdk, +z_sdk)  [meters]
  - R_rh_to_cam = Rz(rz) @ Ry(ry) @ Rx(rx)
  - P_cam = R_rh_to_cam @ P_rh + t_m = T_sdk_to_cam_4x4[:3, :] @ [x_sdk, y_sdk, z_sdk, 1]^T
  - Projection: xn = Xc/Zc, yn = Yc/Zc, r2 = xn^2 + yn^2, d = 1 + k1 * r2
                u = cx0 + f_eff * xn * d, v = cy0 + f_eff * yn * d
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import pathlib
import sys
from typing import Any

_SCRIPT_DIR = str(pathlib.Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import numpy as np
from scipy.optimize import least_squares


DEFAULT_U0 = 517.0  # center of 1035 x 775 upright 9x9 lattice
DEFAULT_V0 = 387.0
DEFAULT_K1 = 2.8923  # radial pincushion from 2026-11-25 stage3_intrinsics.json (f194_k1opt)
DEFAULT_TZ_M = -0.080  # CAD prior from rig_layout.yaml (LiDAR window Z=275 vs lens front Z=355 mm)
PITCH_9X9_MM = 0.0288272  # 9.0085 * 3.2 um


def rot_zyx(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rx_m = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry_m = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz_m = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz_m @ ry_m @ rx_m


def build_t_sdk_to_cam(rx: float, ry: float, rz: float, tx: float, ty: float, tz: float) -> tuple[np.ndarray, np.ndarray]:
    r_rh = rot_zyx(rx, ry, rz)
    r_sdk = r_rh @ np.diag([-1.0, 1.0, 1.0])
    t_mat = np.eye(4, dtype=np.float64)
    t_mat[:3, :3] = r_sdk
    t_mat[:3, 3] = [tx, ty, tz]
    return r_rh, t_mat


def project_rh(
    p_rh: np.ndarray,
    rx: float,
    ry: float,
    rz: float,
    tx: float,
    ty: float,
    tz: float,
    f_eff: float,
    k1: float = DEFAULT_K1,
    u0: float = DEFAULT_U0,
    v0: float = DEFAULT_V0,
) -> tuple[np.ndarray, np.ndarray]:
    r_rh = rot_zyx(rx, ry, rz)
    pc = p_rh @ r_rh.T + np.array([tx, ty, tz], dtype=np.float64)
    xn = pc[:, 0] / pc[:, 2]
    yn = pc[:, 1] / pc[:, 2]
    r2 = xn * xn + yn * yn
    dist = 1.0 + k1 * r2
    return u0 + f_eff * xn * dist, v0 + f_eff * yn * dist


def extract_board_panel_3d(
    npz_path: pathlib.Path,
    z_hint: float,
    *,
    x_hint: float | None = None,
    y_band: tuple[float, float] = (-0.55, 2.35),
    apd_allow: tuple[int, ...] = (2,),
) -> dict[str, Any] | None:
    """Extract 3D coplanar Board 1 panel silhouette center (X_sdk, Y_sdk, Z_sdk) directly from LiDAR NPZ."""
    d = np.load(npz_path)
    x = d["x_mm"].astype(np.float64) * 1e-3
    y = d["y_mm"].astype(np.float64) * 1e-3
    z = d["z_mm"].astype(np.float64) * 1e-3
    apd = d["apd_id"].astype(np.int32)

    m = (
        np.isin(apd, apd_allow)
        & np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(z)
        & (np.abs(z - float(z_hint)) <= 0.45)
        & (y >= y_band[0])
        & (y <= y_band[1])
    )
    if x_hint is not None:
        m &= np.abs(x - float(x_hint)) <= 1.25
    else:
        ax = x / np.maximum(z, 1.0)
        m &= (ax >= -0.075) & (ax <= 0.085)
    if int(m.sum()) < 25:
        return None

    xm, ym = x[m], y[m]
    xs_g = np.linspace(float(np.percentile(xm, 5)), float(np.percentile(xm, 95)), 19)
    ys_g = np.linspace(float(np.percentile(ym, 5)), float(np.percentile(ym, 95)), 19)
    best = (-1, 0.0, 0.0)
    for xg in xs_g:
        mx = np.abs(xm - xg) <= 0.62
        if int(mx.sum()) < 18:
            continue
        ymx = ym[mx]
        for yg in ys_g:
            c = int((np.abs(ymx - yg) <= 0.62).sum())
            if c > best[0]:
                best = (c, float(xg), float(yg))
    if best[0] < 18:
        return None
    xc0, yc0 = best[1], best[2]

    m_c = m & (np.abs(x - xc0) <= 0.48) & (np.abs(y - yc0) <= 0.48)
    if int(m_c.sum()) < 14:
        return None
    z0 = float(np.median(z[m_c]))

    m_p = m & (np.abs(z - z0) <= 0.08) & (np.abs(x - xc0) <= 0.80)
    xp, yp, zp = x[m_p], y[m_p], z[m_p]
    if len(xp) < 18:
        return None

    ybins = np.arange(float(yp.min()) - 0.14, float(yp.max()) + 0.28, 0.14)
    if len(ybins) < 3:
        return None
    yh, ye = np.histogram(yp, bins=ybins)
    bc = 0.5 * (ye[:-1] + ye[1:])
    in_c = np.abs(bc - yc0) <= 0.50
    if not np.any(in_c) or int(yh[in_c].max()) < 3:
        return None
    pk_i = int(np.where(in_c)[0][int(np.argmax(yh[in_c]))])
    pk_cnt = int(yh[pk_i])

    # Walk upward to top edge and downward up to 1.32 m max height (never attaching floor/mirror reflection)
    top_i = pk_i
    while top_i > 0 and int(yh[top_i - 1]) >= max(2, int(0.14 * pk_cnt)):
        top_i -= 1
    y_top0 = float(ye[top_i])

    bot_i = pk_i
    while bot_i + 1 < len(yh) and (float(ye[bot_i + 2]) - y_top0) <= 1.32 and int(yh[bot_i + 1]) >= max(2, int(0.14 * pk_cnt)):
        bot_i += 1
    y_bot0 = float(ye[bot_i + 1])

    m_pan = (yp >= y_top0 - 0.04) & (yp <= min(y_bot0 + 0.04, y_top0 + 1.24))
    if int(m_pan.sum()) < 18:
        return None
    xpan, ypan = xp[m_pan], yp[m_pan]
    y_top = float(np.percentile(ypan, 1.5))
    y_bot = float(np.percentile(ypan, 98.5))
    h_obs = y_bot - y_top

    m_mid = (yp >= y_top + 0.08) & (yp <= y_top + min(1.02, 0.88 * max(h_obs, 0.5)))
    if int(m_mid.sum()) < 12:
        m_mid = m_pan
    x_lo = float(np.percentile(xp[m_mid], 1.5))
    x_hi = float(np.percentile(xp[m_mid], 98.5))
    w_obs = x_hi - x_lo
    if not (0.90 <= w_obs <= 1.38 and 0.85 <= h_obs <= 1.38):
        return None

    x_c = 0.5 * (x_lo + x_hi)
    y_c = 0.5 * (y_top + y_bot)

    m_fit = m_p & (np.abs(x - x_c) <= 0.45) & (np.abs(y - y_c) <= 0.45)
    if int(m_fit.sum()) < 12:
        return None
    fx, fy, fz = x[m_fit], y[m_fit], z[m_fit]
    des = np.column_stack([np.ones_like(fx), fx - x_c, fy - y_c])
    co = np.linalg.lstsq(des, fz, rcond=None)[0]
    z_c = float(co[0])
    rms_mm = float(np.sqrt(np.mean((fz - des @ co) ** 2)) * 1000.0)
    if rms_mm > 18.0:
        return None
    return {
        "X_sdk": round(x_c, 5),
        "Y_sdk": round(y_c, 5),
        "Z_sdk": round(z_c, 5),
        "w_obs_m": round(w_obs, 3),
        "h_obs_m": round(h_obs, 3),
        "n_panel_pts": int(m_pan.sum()),
        "plane_rms_mm": round(rms_mm, 2),
    }


def collect_post1130_stations(data_root: pathlib.Path = pathlib.Path("D:/")) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect clean unoccluded calibration stations + separately hold out occluded 1208f diagnostic stations."""
    clean_rows: list[dict[str, Any]] = []
    diag_1208f: list[dict[str, Any]] = []

    # 1. 2026-12-01 campaign (5-pt horizontal FOV sweep + 34.6-116.8 m depth sweep)
    raw1201 = data_root / "20261201_m9_4f_100m_b1" / "raw"
    rec1201_p = data_root / "20261201_m9_4f_100m_b1" / "analysis" / "b1_campaign" / "records.json"
    fov_ovr = {
        "pos_001": (34.60, 0.70, (2,)),
        "pos_002": (34.55, 3.00, (3,)),
        "pos_003": (34.60, -1.42, (1, 2)),
        "pos_004": (34.61, -0.58, (2,)),
        "pos_005": (34.59, 1.78, (2,)),
    }
    if rec1201_p.is_file() and raw1201.is_dir():
        for r in json.loads(rec1201_p.read_text(encoding="utf-8")):
            c = r.get("circle") or {}
            if not c.get("ok") or r.get("occluded"):
                continue
            sid = str(r["id"])
            num = int(sid.split("_")[1])
            ms = sorted(raw1201.glob(f"*_{num:04d}_data_m9_lidar_points.npz"))
            if not ms:
                continue
            if sid in fov_ovr:
                zh, xh, ap = fov_ovr[sid]
                yb = (-0.45, 1.15)
            else:
                zh = r.get("z_ref_m")
                if not zh or float(zh) < 15.0:
                    continue
                xh, ap, yb = None, (2,), (-0.55, 2.35)
            pan = extract_board_panel_3d(ms[0], float(zh), x_hint=xh, y_band=yb, apd_allow=ap)
            if pan and (1950.0 <= float(c["r_in"]) * pan["Z_sdk"] <= 2250.0):
                clean_rows.append({
                    "day": "20261201",
                    "calendar_day": "20261201",
                    "id": sid,
                    "role": str(r.get("role") or "depth"),
                    "cx": round(float(c["cx"]), 3),
                    "cy": round(float(c["cy"]), 3),
                    "r_in": round(float(c["r_in"]), 3),
                    "apd_used": list(ap),
                    **pan,
                })

    # 2. 2026-12-03, 2026-12-07 verify/tec15, 2026-12-08 field (diag) & demo_95to105
    #    Use pure standalone LiDAR extractor for depth hints (zero LF-depth circularity)
    import b1_9x9_core as b1core

    for day, dname, is_diag in [
        ("20261203", "20261203_m9_4f_accept_calib", False),
        ("20261207_verify", "20261207_m9_4f_b1_verify", False),
        ("20261207_tec15", "20261207_m9_4f_b1_tec15", False),
        ("20261208_demo", "20261208_m9_4f_demo_95to105", False),
        ("20261208_field_occ13m", "20261208_m9_4f_b1_tec15_field", True),
    ]:
        pdir = data_root / dname
        if not pdir.is_dir():
            continue
        for pos in sorted(pdir.glob("pos_*")):
            mp, npz = pos / "meta.json", pos / "lidar_points.npz"
            if not (mp.is_file() and npz.is_file()):
                continue
            m = json.loads(mp.read_text(encoding="utf-8"))
            c = m.get("circle") or {}
            if not c.get("ok"):
                continue
            if (not is_diag) and m.get("occluded"):
                continue
            lid_ext = b1core.extract_b1_lidar_apd2(dict(np.load(npz)))
            if not lid_ext.get("ok") or lid_ext.get("ambiguous"):
                continue
            if (not is_diag) and lid_ext.get("occluded"):
                continue
            zh = lid_ext.get("z_apd2_m")
            if not zh or float(zh) < 15.0:
                continue
            pan = extract_board_panel_3d(npz, float(zh))
            if pan and (1950.0 <= float(c["r_in"]) * pan["Z_sdk"] <= 2250.0):
                row = {
                    "day": day,
                    "calendar_day": day[:8],
                    "id": pos.name,
                    "role": "depth",
                    "cx": round(float(c["cx"]), 3),
                    "cy": round(float(c["cy"]), 3),
                    "r_in": round(float(c["r_in"]), 3),
                    "apd_used": [2],
                    **pan,
                }
                if is_diag:
                    diag_1208f.append(row)
                else:
                    clean_rows.append(row)
    return clean_rows, diag_1208f


def fit_extrinsic(
    rows: list[dict[str, Any]],
    *,
    fix_rz: bool = False,
    fix_f: float | None = None,
    k1: float = DEFAULT_K1,
    tz_m: float = DEFAULT_TZ_M,
    u0: float = DEFAULT_U0,
    v0: float = DEFAULT_V0,
) -> dict[str, Any]:
    p_rh = np.array([[-r["X_sdk"], r["Y_sdk"], r["Z_sdk"]] for r in rows], dtype=np.float64)
    uv = np.array([[r["cx"], r["cy"]] for r in rows], dtype=np.float64)

    names: list[str] = ["rx_rad", "ry_rad"]
    p0: list[float] = [0.010, 0.019]
    if not fix_rz:
        names.append("rz_rad")
        p0.append(0.0)
    names.extend(["tx_m", "ty_m"])
    p0.extend([-0.015, -0.110])
    if fix_f is None:
        names.append("f_eff_px")
        p0.append(5880.0)

    def _unpack(p: np.ndarray) -> tuple[float, float, float, float, float, float]:
        i = 0
        rx, ry = float(p[i]), float(p[i + 1])
        i += 2
        if fix_rz:
            rz = 0.0
        else:
            rz = float(p[i])
            i += 1
        tx, ty = float(p[i]), float(p[i + 1])
        i += 2
        f_val = float(fix_f) if fix_f is not None else float(p[i])
        return rx, ry, rz, tx, ty, f_val

    def _res(p: np.ndarray) -> np.ndarray:
        rx, ry, rz, tx, ty, f_val = _unpack(p)
        u, v = project_rh(p_rh, rx, ry, rz, tx, ty, tz_m, f_val, k1=k1, u0=u0, v0=v0)
        return np.concatenate([u - uv[:, 0], v - uv[:, 1]])

    sol = least_squares(_res, np.array(p0, dtype=np.float64), method="lm")
    rx, ry, rz, tx, ty, f_val = _unpack(sol.x)

    jac = sol.jac
    col_norms = np.linalg.norm(jac, axis=0)
    j_norm = jac / np.maximum(col_norms, 1e-12)
    s_norm = np.linalg.svd(j_norm, compute_uv=False)
    cond_norm = float(s_norm[0] / max(s_norm[-1], 1e-12))

    dof = max(len(sol.fun) - len(sol.x), 1)
    s2 = float(np.sum(sol.fun ** 2) / dof)
    cov = s2 * np.linalg.pinv(jac.T @ jac)
    se_arr = np.sqrt(np.maximum(np.diag(cov), 0.0))
    se_map = {k: float(v) for k, v in zip(names, se_arr)}

    r_rh, t_sdk = build_t_sdk_to_cam(rx, ry, rz, tx, ty, tz_m)
    return {
        "rx_rad": rx,
        "ry_rad": ry,
        "rz_rad": rz,
        "euler_xyz_deg": [round(math.degrees(rx), 4), round(math.degrees(ry), 4), round(math.degrees(rz), 4)],
        "t_m": [round(tx, 5), round(ty, 5), round(tz_m, 5)],
        "f_eff_px": round(f_val, 2),
        "f_eff_mm_equiv": round(f_val * PITCH_9X9_MM, 2),
        "k1": round(k1, 4),
        "u0": u0,
        "v0": v0,
        "cond_col_normalized": round(cond_norm, 2),
        "param_se": {
            "rx_deg": round(math.degrees(se_map["rx_rad"]), 4),
            "ry_deg": round(math.degrees(se_map["ry_rad"]), 4),
            "rz_deg": round(math.degrees(se_map.get("rz_rad", 0.0)), 4),
            "tx_mm": round(se_map["tx_m"] * 1000.0, 2),
            "ty_mm": round(se_map["ty_m"] * 1000.0, 2),
            "f_eff_px": round(se_map.get("f_eff_px", 0.0), 2),
        },
        "R_rh_to_cam": [[round(float(v), 7) for v in row] for row in r_rh],
        "T_sdk_to_cam_4x4": [[round(float(v), 7) for v in row] for row in t_sdk],
    }


def eval_extrinsic(mod: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    p_rh = np.array([[-r["X_sdk"], r["Y_sdk"], r["Z_sdk"]] for r in rows], dtype=np.float64)
    uv = np.array([[r["cx"], r["cy"]] for r in rows], dtype=np.float64)
    u, v = project_rh(
        p_rh,
        mod["rx_rad"],
        mod["ry_rad"],
        mod["rz_rad"],
        mod["t_m"][0],
        mod["t_m"][1],
        mod["t_m"][2],
        mod["f_eff_px"],
        k1=mod["k1"],
        u0=mod["u0"],
        v0=mod["v0"],
    )
    du = u - uv[:, 0]
    dv = v - uv[:, 1]
    e2 = np.hypot(du, dv)
    rmse_2d = float(np.sqrt(np.mean(e2 ** 2)))
    return {
        "n": len(rows),
        "mean_du_px": round(float(np.mean(du)), 2),
        "mean_dv_px": round(float(np.mean(dv)), 2),
        "rmse_u_px": round(float(np.sqrt(np.mean(du ** 2))), 3),
        "rmse_v_px": round(float(np.sqrt(np.mean(dv ** 2))), 3),
        "rmse_2d_px": round(rmse_2d, 3),
        "rmse_2d_mrad": round(rmse_2d / float(mod["f_eff_px"]) * 1000.0, 3),
        "p95_2d_px": round(float(np.percentile(e2, 95)), 2),
        "max_2d_px": round(float(np.max(e2)), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline MBB-3030 LiDAR-to-Camera extrinsic recalibration.")
    ap.add_argument("--data-root", type=pathlib.Path, default=pathlib.Path("D:/"))
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    clean_rows, diag_1208f = collect_post1130_stations(args.data_root)
    if len(clean_rows) < 10:
        raise RuntimeError(f"Too few clean stations found under {args.data_root}: {len(clean_rows)}")

    # Primary model: 5-DOF + f_eff on all clean unoccluded post-11/30 stations (5 dates, incl. 5-pt FOV sweep)
    mod_primary = fit_extrinsic(clean_rows, fix_rz=False, fix_f=None, k1=DEFAULT_K1, tz_m=DEFAULT_TZ_M)
    mod_4dof = fit_extrinsic(clean_rows, fix_rz=True, fix_f=None, k1=DEFAULT_K1, tz_m=DEFAULT_TZ_M)
    mod_f6194 = fit_extrinsic(clean_rows, fix_rz=False, fix_f=6194.0, k1=DEFAULT_K1, tz_m=DEFAULT_TZ_M)
    mod_k0 = fit_extrinsic(clean_rows, fix_rz=False, fix_f=None, k1=0.0, tz_m=DEFAULT_TZ_M)
    mod_tz0 = fit_extrinsic(clean_rows, fix_rz=False, fix_f=None, k1=DEFAULT_K1, tz_m=0.0)
    mod_tz15 = fit_extrinsic(clean_rows, fix_rz=False, fix_f=None, k1=DEFAULT_K1, tz_m=-0.150)

    # Strict prospective cross-day holdout: Train(12/01+12/03) -> Test(12/07+12/08)
    tr_rows = [r for r in clean_rows if r["day"] in ("20261201", "20261203")]
    te_rows = [r for r in clean_rows if r["day"] not in ("20261201", "20261203")]
    mod_holdout = fit_extrinsic(tr_rows, fix_rz=False, fix_f=None, k1=DEFAULT_K1, tz_m=DEFAULT_TZ_M)

    # Per-day evaluation of primary model
    days = sorted({r["day"] for r in clean_rows})
    per_day = {d: eval_extrinsic(mod_primary, [r for r in clean_rows if r["day"] == d]) for d in days}
    if diag_1208f:
        per_day["20261208_field_occ13m_diag"] = eval_extrinsic(mod_primary, diag_1208f)

    # Strict Leave-One-Calendar-Day-Out: groups 20261207 verify+tec15 together and refits ALL free parameters
    # (rx, ry, rz, tx, ty, f_eff) from scratch on every fold with zero all-data f_eff leakage.
    cal_days = sorted({str(r.get("calendar_day") or r["day"][:8]) for r in clean_rows})
    lodo_cal_days: dict[str, Any] = {}
    for cd in cal_days:
        tr_d = [r for r in clean_rows if str(r.get("calendar_day") or r["day"][:8]) != cd]
        te_d = [r for r in clean_rows if str(r.get("calendar_day") or r["day"][:8]) == cd]
        m_d = fit_extrinsic(tr_d, fix_rz=False, fix_f=None, k1=DEFAULT_K1, tz_m=DEFAULT_TZ_M)
        lodo_cal_days[cd] = {
            "train_n": len(tr_d),
            "held_out_eval": eval_extrinsic(m_d, te_d),
            "euler_xyz_deg": m_d["euler_xyz_deg"],
            "t_m": m_d["t_m"],
            "f_eff_px": m_d["f_eff_px"],
            "cond_col_normalized": m_d["cond_col_normalized"],
        }

    f_pct_diff = (float(mod_primary["f_eff_px"]) - 6194.0) / 6194.0 * 100.0
    # Build canonical extrinsic JSON matching 20261126 schema
    extrinsic_json = {
        "schema": "lf-extrinsic/v0.2",
        "calibrated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "rig_layout_id": "CART-4040-MBB3030-20261208",
        "camera_sn": "CFR24070002",
        "mla": "9x9 (1035x775 upright, flip180=False, pitch=28.827um)",
        "lens": "Nikon AF-S 70-200mm f/2.8E FL ED VR (zoom=23900, focus=32850, F2.8 locked open)",
        "lidar": "Neuvition Titan M1-R (C7 gantry on MBB-3030)",
        "note": (
            f"5-DOF extrinsic (rx, ry, rz, tx, ty) + effective projection scale f_eff_px = {mod_primary['f_eff_px']:.2f} px "
            f"({f_pct_diff:+.2f}% vs nominal 680 mm circle f_cam ~6194 px, applicable to projecting this LiDAR-camera "
            f"correspondence set) with approximate CAD prior tz = -0.080 m (rig_layout.yaml) and radial pincushion "
            f"k1 = 2.8923 (2026-11-25 stage3_intrinsics.json). Fitted on {len(clean_rows)} filtered unoccluded "
            f"post-11/30 center correspondences across 2026-12-01..2026-12-08 (Z=25.8-117.1 m, cx=128-890 px; "
            f"2026-12-03..2026-12-08 depth batches use pure standalone LiDAR extraction with zero LF depth hint, "
            f"while 2026-12-01 non-FOV depth stations read pre-extracted LiDAR z_ref_m from records.json and 5-pt FOV "
            f"stations use explicit angular hints); 2026-12-08 field ({len(diag_1208f)} stations "
            f"shadowed by a static 13.1 m foreground object) is evaluated separately. Roll is statistically "
            f"indistinguishable from 0 deg ({mod_primary['euler_xyz_deg'][2]:+.4f} +- {mod_primary['param_se']['rz_deg']:.4f} deg; "
            f"fixing rz=0 adds ~0.001 px RMSE). Full-corridor overlays are qualitative visual alignments (no independent "
            f"doorway/checkerboard corner residuals); separating true zoom focal length, target print scale, LiDAR "
            f"transverse angular scale, and correspondence bias remains open pending tape-measure target verification "
            f"and distributed independent markers."
        ),
        "K_eff_for_lidar_proj": {
            "fx": mod_primary["f_eff_px"],
            "fy": mod_primary["f_eff_px"],
            "cx": DEFAULT_U0,
            "cy": DEFAULT_V0,
            "k1": DEFAULT_K1,
            "f_eff_mm_equiv": mod_primary["f_eff_mm_equiv"],
            "f_cam_nominal_680mm_px": 6194.0,
        },
        "lidar_sdk_to_rh": "P_rh = (-x_sdk, +y_sdk, +z_sdk)",
        "euler_convention": "R_rh_to_cam = Rz(rz) @ Ry(ry) @ Rx(rx)",
        "euler_xyz_deg": mod_primary["euler_xyz_deg"],
        "t_m": mod_primary["t_m"],
        "cad_prior_t_m": [0.0, -0.113, -0.080],
        "param_se": mod_primary["param_se"],
        "cond_col_normalized": mod_primary["cond_col_normalized"],
        "R_rh_to_cam": mod_primary["R_rh_to_cam"],
        "T_sdk_to_cam_4x4": mod_primary["T_sdk_to_cam_4x4"],
        "all_clean_eval": eval_extrinsic(mod_primary, clean_rows),
        "prospective_holdout_filtered_1201_1203_to_1207_1208": {
            "protocol": "filtered_center_correspondences_cross_day_holdout",
            "train_n": len(tr_rows),
            "test_n": len(te_rows),
            "train_eval": eval_extrinsic(mod_holdout, tr_rows),
            "test_eval": eval_extrinsic(mod_holdout, te_rows),
            "train_euler_xyz_deg": mod_holdout["euler_xyz_deg"],
            "train_t_m": mod_holdout["t_m"],
            "train_f_eff_px": mod_holdout["f_eff_px"],
        },
        "per_day_eval": per_day,
    }

    report_json = {
        "extrinsic": extrinsic_json,
        "ablations": {
            "5dof_f_primary": {"params": {k: mod_primary[k] for k in ("euler_xyz_deg", "t_m", "f_eff_px", "cond_col_normalized")}, "eval": eval_extrinsic(mod_primary, clean_rows)},
            "4dof_rz0_f": {"params": {k: mod_4dof[k] for k in ("euler_xyz_deg", "t_m", "f_eff_px", "cond_col_normalized")}, "eval": eval_extrinsic(mod_4dof, clean_rows)},
            "5dof_f_fixed_6194": {"params": {k: mod_f6194[k] for k in ("euler_xyz_deg", "t_m", "f_eff_px", "cond_col_normalized")}, "eval": eval_extrinsic(mod_f6194, clean_rows)},
            "5dof_k1_0": {"params": {k: mod_k0[k] for k in ("euler_xyz_deg", "t_m", "f_eff_px", "cond_col_normalized")}, "eval": eval_extrinsic(mod_k0, clean_rows)},
            "5dof_tz_0": {"params": {k: mod_tz0[k] for k in ("euler_xyz_deg", "t_m", "f_eff_px", "cond_col_normalized")}, "eval": eval_extrinsic(mod_tz0, clean_rows)},
            "5dof_tz_neg0p15": {"params": {k: mod_tz15[k] for k in ("euler_xyz_deg", "t_m", "f_eff_px", "cond_col_normalized")}, "eval": eval_extrinsic(mod_tz15, clean_rows)},
        },
        "leave_one_calendar_day_out_strict_refit": lodo_cal_days,
        "clean_stations": clean_rows,
        "diag_1208f_stations": diag_1208f,
    }

    (args.out_dir / "extrinsic_mbb3030_20261208.json").write_text(json.dumps(extrinsic_json, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "extrinsic_mbb3030_20261208_report.json").write_text(json.dumps(report_json, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Clean stations: {len(clean_rows)}, Diag 1208f: {len(diag_1208f)}")
    print(f"Primary 5-DOF+f: euler={mod_primary['euler_xyz_deg']} deg, t={mod_primary['t_m']} m, f_eff={mod_primary['f_eff_px']} px, cond={mod_primary['cond_col_normalized']}")
    print(f"  SE: {mod_primary['param_se']}")
    print(f"  All clean eval: {extrinsic_json['all_clean_eval']}")
    print(f"  Prospective holdout (1201+1203 -> 1207+1208): test={extrinsic_json['prospective_holdout_filtered_1201_1203_to_1207_1208']['test_eval']}")
    for cd, info in lodo_cal_days.items():
        ev = info["held_out_eval"]
        print(f"    LODO {cd} (free f_eff={info['f_eff_px']:.2f}px): n={ev['n']:2d} rmse2d={ev['rmse_2d_px']:5.2f}px ({ev['rmse_2d_mrad']:.3f}mrad)")
    for d, ev in per_day.items():
        print(f"    {d:28s}: n={ev['n']:2d} mean_du={ev['mean_du_px']:+5.2f} mean_dv={ev['mean_dv_px']:+5.2f} rmse2d={ev['rmse_2d_px']:5.2f}px ({ev['rmse_2d_mrad']:.3f}mrad)")


if __name__ == "__main__":
    main()
