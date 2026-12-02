"""Stage 3 (Center Intrinsics K/D & PnP Z) and Stage 4 (Disp2Depth coef & Field Offset) for 200mm Cross 5x5."""
import json
import os
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import cv2
cv2.setNumThreads(4)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg, optimize

t0_all = time.time()
OUT = r"D:\20261125\calib_200mm_cross5x5"
z = np.load(os.path.join(OUT, "cross5x5_corners_v2.npz"))
fnames = z["filenames"]
sb_xy = z["sb_corners_xy"]  # (63, 9, 40, 2)
lk_xy = z["lk_corners_xy"]  # (63, 9, 40, 2)
UV_ALL = z["uv_all"].astype(np.float64)
nr, nc = [int(v) for v in z["image_hw"]]
N = len(fnames)
SIDE = np.array([0, 1, 2, 3, 5, 6, 7, 8])
UV = UV_ALL[SIDE]
NORM2 = np.sum(UV**2, axis=1)
pitch_mm = 13.0144 * 0.0032  # 0.041646 mm

# Group corridor stations by timestamp gaps (>25 s)
times_s = []
for fn in fnames:
    hhmmss = str(fn).split("_")[1][8:14]
    times_s.append(int(hhmmss[:2]) * 3600 + int(hhmmss[2:4]) * 60 + int(hhmmss[4:6]))
station_id = np.zeros(N, dtype=int)
cur_st = 0
for i in range(1, N):
    if times_s[i] - times_s[i - 1] > 25:
        cur_st += 1
    station_id[i] = cur_st
n_stations = cur_st + 1

# ============================================================================
# STAGE 3: Center View Intrinsics (K, D) & Per-Corner PnP Z
# ============================================================================
obj_pt = np.zeros((5, 8, 3), dtype=np.float32)
for r in range(5):
    for c_i in range(8):
        obj_pt[r, c_i] = [c_i * 100.0, r * 100.0, 0.0]
obj_pt = obj_pt.reshape(-1, 3)
cpts = [sb_xy[i, 4].reshape(-1, 1, 2).astype(np.float32) for i in range(N)]


def eval_pnp_for_KD(K, D):
    Z_all = np.zeros((N, 40), dtype=np.float64)
    pve = np.zeros(N, dtype=np.float64)
    tilts = np.zeros(N, dtype=np.float64)
    for i in range(N):
        ok, rv, tv = cv2.solvePnP(obj_pt, cpts[i], K, D, flags=cv2.SOLVEPNP_IPPE)
        rv, tv = cv2.solvePnPRefineLM(obj_pt, cpts[i], K, D, rv, tv)
        proj, _ = cv2.projectPoints(obj_pt, rv, tv, K, D)
        err = np.linalg.norm(proj.reshape(-1, 2) - cpts[i].reshape(-1, 2), axis=1)
        pve[i] = float(np.sqrt(np.mean(err**2)))
        R, _ = cv2.Rodrigues(rv)
        Z_all[i] = ((obj_pt.astype(np.float64) @ R.T) + tv.ravel())[:, 2]
        tilts[i] = float(np.degrees(np.arccos(np.clip(abs(R[2, 2]), 0.0, 1.0))))
    rms = float(np.sqrt(np.mean(pve**2)))
    return rms, Z_all, pve, tilts


def station_z_cv(Z_arr):
    cvs = []
    for st in range(n_stations):
        idx = np.where(station_id == st)[0]
        if len(idx) >= 3:
            zm = Z_arr[idx].mean(axis=1)
            cvs.append(100.0 * float(np.std(zm) / np.mean(zm)))
    return round(float(np.mean(cvs)), 4), round(float(np.max(cvs)), 4)


def fit_k1_for_focal(f_mm):
    f_px = f_mm / pitch_mm
    K = np.array([[f_px, 0.0, (nc - 1) / 2.0], [0.0, f_px, (nr - 1) / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    opt = optimize.minimize_scalar(
        lambda k1: eval_pnp_for_KD(K, np.array([k1, 0.0, 0.0, 0.0, 0.0]))[0],
        bounds=(-1.0, 6.0), method="bounded", options={"xatol": 1e-3}
    )
    k1_best = float(opt.x)
    D = np.array([k1_best, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    rms, Z_all, pve, tilts = eval_pnp_for_KD(K, D)
    cv_mean, cv_max = station_z_cv(Z_all)
    # Estimate SE via finite-difference curvature of SSE
    h = 0.05
    r_p = eval_pnp_for_KD(K, np.array([k1_best + h, 0, 0, 0, 0]))[0]
    r_m = eval_pnp_for_KD(K, np.array([k1_best - h, 0, 0, 0, 0]))[0]
    sse0 = (rms**2) * (N * 40 * 2)
    sse_p = (r_p**2) * (N * 40 * 2)
    sse_m = (r_m**2) * (N * 40 * 2)
    d2 = (sse_p - 2 * sse0 + sse_m) / (h * h)
    sigma2 = sse0 / (N * 40 * 2 - N * 6 - 1)
    k1_se = float(np.sqrt(2.0 * sigma2 / max(d2, 1e-12)))
    edge_dr_px = float(((nc - 1) / 2.0) * k1_best * (((nc - 1) / 2.0) / f_px) ** 2)
    info = {
        "f_mm": f_mm, "fx_px": round(f_px, 2), "cx": round((nc - 1) / 2.0, 2), "cy": round((nr - 1) / 2.0, 2),
        "k1": round(k1_best, 4), "k1_se": round(k1_se, 4),
        "edge_pincushion_px": round(edge_dr_px, 2),
        "edge_pincushion_pct": round(100.0 * edge_dr_px / ((nc - 1) / 2.0), 3),
        "reproj_rms_px": round(rms, 4), "pve_p50_max": [round(float(np.median(pve)), 4), round(float(pve.max()), 4)],
        "station_Z_CV_mean_max_pct": [cv_mean, cv_max],
        "Z_range_m": [round(float(Z_all.min() / 1000.0), 2), round(float(Z_all.max() / 1000.0), 2)],
        "tilt_deg_p50_p95_max": [round(float(np.median(tilts)), 2), round(float(np.percentile(tilts, 95)), 2), round(float(tilts.max()), 2)],
    }
    print(f"STAGE3_OPT f={f_mm}mm:", json.dumps(info), flush=True)
    return info, K, D, Z_all, pve


# Scan k1 grid for plot
K_194_base = np.array([[194.0 / pitch_mm, 0.0, (nc - 1) / 2.0], [0.0, 194.0 / pitch_mm, (nr - 1) / 2.0], [0.0, 0.0, 1.0]])
D_zero = np.zeros(5)
rms_nd, Z_nd, pve_nd, _ = eval_pnp_for_KD(K_194_base, D_zero)
cv_nd = station_z_cv(Z_nd)
print(f"STAGE3_NODIST f=194mm: reproj_rms={rms_nd:.4f} px, station_Z_CV={cv_nd}", flush=True)

info_194, K_194, D_194, Z_194, pve_194 = fit_k1_for_focal(194.0)
info_200, K_200, D_200, Z_200, pve_200 = fit_k1_for_focal(200.0)

k1_grid = np.linspace(-0.5, 5.0, 12)
k1_scan_rms, k1_scan_cv = [], []
for kv in k1_grid:
    r_k, z_k, _, _ = eval_pnp_for_KD(K_194_base, np.array([kv, 0, 0, 0, 0]))
    k1_scan_rms.append(r_k)
    k1_scan_cv.append(station_z_cv(z_k)[0])

K_primary, D_primary, Z_primary, K_primary_name = K_194, D_194, Z_194, "K_nom194_k1opt"

# ============================================================================
# STAGE 4: Disp2Depth (coef) & Spatial Field Offset Calibration + Holdouts
# ============================================================================
def fit_direct_curves(pts_all, Z_mm_all, K_ref):
    curves = {"H_pm1": (3, 5, 0, 1), "V_pm1": (1, 7, 1, 1), "H_pm2": (2, 6, 0, 2), "V_pm2": (0, 8, 1, 2)}
    out = {}
    raw_data = {}
    for nm, (mi, pi, comp, k) in curves.items():
        x_inv = (1000.0 / Z_mm_all).ravel()
        d_val = ((pts_all[:, pi, :, comp] - pts_all[:, mi, :, comp]) / (2.0 * k)).ravel()
        fr_id = np.repeat(np.arange(N), 40)
        raw_data[nm] = (x_inv, d_val, fr_id)
    for r in (1, 2):
        raw_data[f"Cross_pm{r}"] = tuple(
            np.concatenate([raw_data[f"H_pm{r}"][j], raw_data[f"V_pm{r}"][j]]) for j in range(3)
        )

    f_eff_mm = 0.5 * (K_ref[0, 0] + K_ref[1, 1]) * pitch_mm
    for nm, (x, d, fid) in raw_data.items():
        X = np.c_[x, np.ones(len(x))]
        A, C = np.linalg.lstsq(X, d, rcond=None)[0]
        pred = A * x + C
        res = d - pred
        r2 = float(1.0 - np.sum(res**2) / np.sum((d - d.mean())**2))
        z0_m = float(-A / C) if abs(C) > 1e-12 else None
        loo_drms, loo_mae_m, loo_rel_pct = [], [], []
        for i in range(N):
            te = fid == i
            tr = ~te
            a_i, c_i = np.linalg.lstsq(X[tr], d[tr], rcond=None)[0]
            loo_drms.append(float(np.sqrt(np.mean((d[te] - (a_i * x[te] + c_i))**2))))
            inv_z = (d[te] - c_i) / a_i
            ok_z = inv_z > 0
            if ok_z.any():
                z_true = 1.0 / x[te][ok_z]
                z_pred = 1.0 / inv_z[ok_z]
                loo_mae_m.append(float(np.mean(np.abs(z_pred - z_true))))
                loo_rel_pct.append(float(100.0 * np.mean(np.abs(z_pred - z_true) / z_true)))
        b_step_mm = float(abs(A) * pitch_mm / (f_eff_mm / 1000.0))
        out[nm] = {
            "A_px_m": round(float(A), 4), "C_px": round(float(C), 5),
            "Z0_focus_m": round(z0_m, 2) if z0_m is not None else None,
            "B_step_mm": round(b_step_mm, 3),
            "model_D_eq_minus_d_coef": {"a_mm": round(float(-A * 1000.0), 2), "b_mm": 0.0, "c": round(float(-C), 5)},
            "R2": round(r2, 5),
            "disp_rms_px": round(float(np.sqrt(np.mean(res**2))), 4),
            "LOO_disp_rms_px": round(float(np.mean(loo_drms)), 4),
            "LOO_depth_MAE_m": round(float(np.mean(loo_mae_m)), 3),
            "LOO_depth_rel_MAE_pct": round(float(np.mean(loo_rel_pct)), 2),
        }
    return out


def make_basis_fn(kind, y_lo=95.0, y_hi=390.0):
    if kind == "curve_only":
        return 0, lambda xy: np.zeros(xy.shape[:-1] + (0,), dtype=np.float64)
    if kind == "view_const":
        return 1, lambda xy: np.ones(xy.shape[:-1] + (1,), dtype=np.float64)
    if kind == "poly1_xy":
        def bfn(xy):
            xn = (xy[..., 0] - (nc - 1) / 2.0) / ((nc - 1) / 2.0)
            yn = (xy[..., 1] - (nr - 1) / 2.0) / ((nr - 1) / 2.0)
            return np.stack([np.ones_like(xn), xn, yn], axis=-1)
        return 3, bfn
    if kind == "poly2_x_lin_y":
        def bfn(xy):
            xn = (xy[..., 0] - (nc - 1) / 2.0) / ((nc - 1) / 2.0)
            yn = (xy[..., 1] - 0.5 * (y_lo + y_hi)) / (0.5 * (y_hi - y_lo))
            return np.stack([np.ones_like(xn), xn, yn, xn**2, xn * yn], axis=-1)
        return 5, bfn
    if kind == "poly2_xy":
        def bfn(xy):
            xn = (xy[..., 0] - (nc - 1) / 2.0) / ((nc - 1) / 2.0)
            yn = (xy[..., 1] - (nr - 1) / 2.0) / ((nr - 1) / 2.0)
            return np.stack([np.ones_like(xn), xn, yn, xn**2, xn * yn, yn**2], axis=-1)
        return 6, bfn
    if kind in ("bilinear_5x2_band", "bilinear_4x2_band", "bilinear_4x3_full"):
        if kind == "bilinear_5x2_band":
            nx, ny, y0, y1 = 5, 2, y_lo, y_hi
        elif kind == "bilinear_4x2_band":
            nx, ny, y0, y1 = 4, 2, y_lo, y_hi
        else:
            nx, ny, y0, y1 = 4, 3, 0.0, float(nr - 1)
        nn = nx * ny

        def bfn(xy):
            tx = np.clip(xy[..., 0] / float(nc - 1), 0.0, 1.0) * (nx - 1)
            ty = np.clip((xy[..., 1] - y0) / (y1 - y0), 0.0, 1.0) * (ny - 1)
            ix = np.minimum(np.floor(tx).astype(int), nx - 2)
            iy = np.minimum(np.floor(ty).astype(int), ny - 2)
            fx, fy = tx - ix, ty - iy
            out = np.zeros(xy.shape[:-1] + (nn,), dtype=np.float64)
            flat = out.reshape(-1, nn)
            rows = np.arange(len(flat))
            for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
                flat[rows, ((iy + dy) * nx + ix + dx).ravel()] += w.ravel()
            return out
        return nn, bfn
    raise ValueError(kind)


def eval_field_suite(obs_name, pts_all, Z_mm_all, K_ref, exclude_idx=()):
    keep_ids = [i for i in range(N) if i not in exclude_idx]
    frames = []
    for i in keep_ids:
        frames.append({
            "idx": i, "station": int(station_id[i]),
            "center": pts_all[i, 4], "side": pts_all[i, SIDE],
            "delta": pts_all[i, SIDE] - pts_all[i, 4][None, :, :],
            "Z": Z_mm_all[i],
        })
    nf = len(frames)

    order_z = sorted(range(nf), key=lambda k: float(frames[k]["Z"].mean()))
    n20 = max(1, int(np.ceil(0.20 * nf)))
    near_te = order_z[:n20]
    near_tr = order_z[n20:]
    far_te = order_z[-n20:]
    far_tr = order_z[:-n20]

    models = ["curve_only", "view_const", "poly1_xy", "poly2_x_lin_y", "poly2_xy", "bilinear_4x2_band", "bilinear_5x2_band", "bilinear_4x3_full"]
    suite_res = {}
    fitted_full = {}

    for mname in models:
        nn, bfn = make_basis_fn(mname)
        npar = 2 + 8 * 2 * nn
        qs, bs, ws = [], [], []
        for f in frames:
            w = bfn(f["side"])
            ws.append(w)
            q = np.zeros((npar, npar), dtype=np.float64)
            b = np.zeros(npar, dtype=np.float64)
            des = np.c_[1000.0 / f["Z"], np.ones(40)]
            q[:2, :2] = 8.0 * (des.T @ des)
            proj = np.einsum("vnc,vc->vn", f["delta"], UV) / NORM2[:, None]
            b[:2] = des.T @ proj.sum(axis=0)
            if nn > 0:
                for v in range(8):
                    wv = w[v]
                    for comp in range(2):
                        fi = slice(2 + (v * 2 + comp) * nn, 2 + (v * 2 + comp + 1) * nn)
                        q[fi, fi] = (wv.T @ wv) / NORM2[v]
                        cr = (UV[v, comp] / NORM2[v]) * (des.T @ wv)
                        q[:2, fi] = cr
                        q[fi, :2] = cr.T
                        b[fi] = (wv.T @ f["delta"][v, :, comp]) / NORM2[v]
            qs.append(q)
            bs.append(b)

        Q_all = sum(qs)
        B_all = sum(bs)

        def fit_qb(Q, B, compute_cond=False):
            ids = np.arange(npar) if nn == 0 else np.r_[0, np.arange(2, npar)]
            qq = Q[np.ix_(ids, ids)]
            bb = B[ids]
            sc = np.sqrt(np.maximum(np.diag(qq), 0.0))
            if np.any(sc <= 1e-12):
                return None, {"status": "UNOBSERVED_NODE", "npar": len(ids), "rank": 0}
            corr = qq / sc[:, None] / sc[None, :]
            diag_out = {"status": "OK", "npar": len(ids), "rank": len(ids), "cond": None}
            if compute_cond:
                eig = linalg.eigvalsh(corr)
                rank = int(np.sum(eig > max(eig[-1], 1.0) * 1e-10))
                cond = float(np.sqrt(eig[-1] / max(eig[0], 1e-30)))
                diag_out["rank"] = rank
                diag_out["cond"] = round(cond, 2)
                if rank < len(ids):
                    diag_out["status"] = "RANK_DEFICIENT"
                    return None, diag_out
            try:
                sol = linalg.solve(corr, bb / sc, assume_a="pos") / sc
            except linalg.LinAlgError:
                return None, {"status": "SINGULAR", "npar": len(ids), "rank": 0}
            beta = np.zeros(npar, dtype=np.float64)
            beta[ids] = sol
            if nn > 0:
                field = beta[2:].reshape(8, 2, nn)
                w_c = bfn(np.array([[(nc - 1) / 2.0, (nr - 1) / 2.0]]))
                f_c = np.einsum("ni,vci->vc", w_c, field)
                q_shift = float(np.mean(np.einsum("vc,vc->v", f_c, UV) / NORM2))
                if mname in ("view_const", "poly1_xy", "poly2_x_lin_y", "poly2_xy"):
                    field[:, :, 0] -= q_shift * UV
                else:
                    field -= q_shift * UV[:, :, None]
                beta[1] += q_shift
            return beta, diag_out

        def eval_subset(beta, te_ids):
            alongs, perps, xys, z_errs, z_rels, z_preds_f, z_trues_f, st_ids = [], [], [], [], [], [], [], []
            n_inv = 0
            A, C = beta[0], beta[1]
            for k in te_ids:
                f = frames[k]
                off = np.einsum("vni,vci->vnc", ws[k], beta[2:].reshape(8, 2, nn)) if nn > 0 else 0.0
                d_pred = A * (1000.0 / f["Z"]) + C
                res = f["delta"] - off - UV[:, None, :] * d_pred[None, :, None]
                al = np.einsum("vnc,vc->vn", res, UV) / NORM2[:, None]
                pp = (res[..., 1] * UV[:, 0, None] - res[..., 0] * UV[:, 1, None]) / NORM2[:, None]
                alongs.append(float(np.sqrt(np.mean(al**2))))
                perps.append(float(np.sqrt(np.mean(pp**2))))
                xys.append(float(np.sqrt(np.mean(np.sum(res**2, axis=-1) / NORM2[:, None]))))
                corr_d = np.einsum("vnc,vc->vn", f["delta"] - off, UV) / NORM2[:, None]
                d_bar = corr_d.mean(axis=0)
                inv_z = (d_bar - C) / A
                ok = inv_z > 0
                n_inv += int((~ok).sum())
                if ok.any():
                    zt = f["Z"][ok] / 1000.0
                    zp = 1.0 / inv_z[ok]
                    z_errs.append(np.abs(zp - zt))
                    z_rels.append(100.0 * np.abs(zp - zt) / zt)
                    z_preds_f.append(float(np.median(zp)))
                    z_trues_f.append(float(np.mean(zt)))
                    st_ids.append(f["station"])
            all_err = np.concatenate(z_errs) if z_errs else np.array([np.nan])
            all_rel = np.concatenate(z_rels) if z_rels else np.array([np.nan])
            st_cvs = []
            z_preds_a = np.array(z_preds_f)
            st_a = np.array(st_ids)
            for st in np.unique(st_a):
                m = st_a == st
                if m.sum() >= 3:
                    st_cvs.append(100.0 * float(np.std(z_preds_a[m]) / np.mean(z_preds_a[m])))
            return {
                "along_rms_px": round(float(np.mean(alongs)), 4),
                "perp_rms_px": round(float(np.mean(perps)), 4),
                "XY_rms_px": round(float(np.mean(xys)), 4),
                "depth_MAE_m": round(float(np.mean(all_err)), 3),
                "depth_RMSE_m": round(float(np.sqrt(np.mean(all_err**2))), 3),
                "depth_rel_MAE_pct": round(float(np.mean(all_rel)), 2),
                "station_Z_CV_pct": round(float(np.mean(st_cvs)), 2) if st_cvs else None,
                "invalid_corners": n_inv,
                "frame_z_true": z_trues_f, "frame_z_pred": z_preds_f,
            }

        beta_full, diag_full = fit_qb(Q_all, B_all, compute_cond=True)
        if beta_full is None:
            print(f"[{obs_name}] {mname:18s}: FAILED ({diag_full})", flush=True)
            suite_res[mname] = {"full_diag": diag_full}
            continue

        fitted_full[mname] = (beta_full, ws, frames, qs, bs)
        in_eval = eval_subset(beta_full, list(range(nf)))

        loo_al, loo_pp, loo_xy, loo_err_list, loo_rel_list = [], [], [], [], []
        loo_zp, loo_zt, loo_st = [], [], []
        loo_inv = 0
        loo_ok = True
        for k in range(nf):
            bk, _ = fit_qb(Q_all - qs[k], B_all - bs[k], compute_cond=False)
            if bk is None:
                loo_ok = False
                break
            ek = eval_subset(bk, [k])
            loo_al.append(ek["along_rms_px"])
            loo_pp.append(ek["perp_rms_px"])
            loo_xy.append(ek["XY_rms_px"])
            loo_err_list.append(ek["depth_MAE_m"])
            loo_rel_list.append(ek["depth_rel_MAE_pct"])
            loo_inv += ek["invalid_corners"]
            loo_zp.extend(ek["frame_z_pred"])
            loo_zt.extend(ek["frame_z_true"])
            loo_st.append(frames[k]["station"])

        b_near, d_near = fit_qb(sum(qs[j] for j in near_tr), sum(bs[j] for j in near_tr), compute_cond=True)
        e_near = eval_subset(b_near, near_te) if b_near is not None else {"status": d_near["status"]}
        b_far, d_far = fit_qb(sum(qs[j] for j in far_tr), sum(bs[j] for j in far_tr), compute_cond=True)
        e_far = eval_subset(b_far, far_te) if b_far is not None else {"status": d_far["status"]}

        st_cvs_loo = []
        if loo_ok:
            zp_a, st_a = np.array(loo_zp), np.array(loo_st)
            for st in np.unique(st_a):
                m = st_a == st
                if m.sum() >= 3:
                    st_cvs_loo.append(100.0 * float(np.std(zp_a[m]) / np.mean(zp_a[m])))

        bins_loo = {}
        if loo_ok:
            zt_a, zp_a = np.array(loo_zt), np.array(loo_zp)
            for bnm, lo, hi in [("18_25m", 17, 25), ("25_35m", 25, 35), ("35_47m", 35, 50)]:
                bm = (zt_a >= lo) & (zt_a < hi)
                if bm.any():
                    bins_loo[bnm] = {
                        "n": int(bm.sum()),
                        "MAE_m": round(float(np.mean(np.abs(zp_a[bm] - zt_a[bm]))), 3),
                        "rel_pct": round(float(100.0 * np.mean(np.abs(zp_a[bm] - zt_a[bm]) / zt_a[bm])), 2),
                    }

        f_eff_mm = 0.5 * (K_ref[0, 0] + K_ref[1, 1]) * pitch_mm
        A_f, C_f = float(beta_full[0]), float(beta_full[1])
        z0_m = float(-A_f / C_f) if abs(C_f) > 1e-12 else None
        b_step_mm = float(abs(A_f) * pitch_mm / (f_eff_mm / 1000.0))

        row = {
            "full_diag": diag_full,
            "A_px_m": round(A_f, 4), "C_px_center_gauge": round(C_f, 5),
            "Z0_center_m": round(z0_m, 2) if z0_m else None,
            "B_step_mm": round(b_step_mm, 3),
            "in_sample": {k: v for k, v in in_eval.items() if not k.startswith("frame_")},
            "LOO": {
                "ok": loo_ok,
                "along_rms_px": round(float(np.mean(loo_al)), 4) if loo_ok else None,
                "perp_rms_px": round(float(np.mean(loo_pp)), 4) if loo_ok else None,
                "XY_rms_px": round(float(np.mean(loo_xy)), 4) if loo_ok else None,
                "depth_MAE_m": round(float(np.mean(loo_err_list)), 3) if loo_ok else None,
                "depth_rel_MAE_pct": round(float(np.mean(loo_rel_list)), 2) if loo_ok else None,
                "station_Z_CV_pct": round(float(np.mean(st_cvs_loo)), 2) if st_cvs_loo else None,
                "invalid_corners": loo_inv,
                "by_depth_bin": bins_loo,
            },
            "near_20pct_holdout": {k: v for k, v in e_near.items() if not k.startswith("frame_")},
            "far_20pct_holdout": {k: v for k, v in e_far.items() if not k.startswith("frame_")},
        }
        suite_res[mname] = row
        z0_s = f"{z0_m:6.1f}m" if z0_m is not None else "   None"
        al_s = f"{row['LOO']['along_rms_px']:.4f}" if loo_ok else "  None"
        mae_s = f"{row['LOO']['depth_MAE_m']:.3f}" if loo_ok else " None"
        rel_s = f"{row['LOO']['depth_rel_MAE_pct']:.2f}%" if loo_ok else " None"
        print(
            f"[{obs_name}] {mname:18s} | cond={diag_full['cond']:6.1f} | A={A_f:7.3f} C={C_f:+.4f} Z0={z0_s} B={b_step_mm:.2f}mm "
            f"| LOO along={al_s}px MAE={mae_s}m ({rel_s}) stCV={row['LOO']['station_Z_CV_pct']}% "
            f"| Near={e_near.get('depth_rel_MAE_pct')}% Far={e_far.get('depth_rel_MAE_pct')}%",
            flush=True,
        )
    return suite_res, fitted_full


print("\n=== DIRECT COEF CURVES (LK) ===", flush=True)
direct_lk = fit_direct_curves(lk_xy, Z_primary, K_primary)
for k, v in direct_lk.items():
    print(f"  [LK] {k:10s}: A={v['A_px_m']:7.3f}, C={v['C_px']:+.5f}, Z0={v['Z0_focus_m']:6.1f}m, B_step={v['B_step_mm']:.3f}mm, R2={v['R2']:.5f}, LOO_rms={v['LOO_disp_rms_px']:.4f}px, LOO_MAE={v['LOO_depth_MAE_m']:.2f}m ({v['LOO_depth_rel_MAE_pct']:.2f}%)", flush=True)

print("\n=== DIRECT COEF CURVES (SB) ===", flush=True)
direct_sb = fit_direct_curves(sb_xy, Z_primary, K_primary)
for k, v in direct_sb.items():
    print(f"  [SB] {k:10s}: A={v['A_px_m']:7.3f}, C={v['C_px']:+.5f}, Z0={v['Z0_focus_m']:6.1f}m, B_step={v['B_step_mm']:.3f}mm, R2={v['R2']:.5f}, LOO_rms={v['LOO_disp_rms_px']:.4f}px, LOO_MAE={v['LOO_depth_MAE_m']:.2f}m ({v['LOO_depth_rel_MAE_pct']:.2f}%)", flush=True)

print("\n=== FIELD OFFSET SUITE (LK, all 63 frames) ===", flush=True)
suite_lk, full_lk = eval_field_suite("LK", lk_xy, Z_primary, K_primary)

print("\n=== FIELD OFFSET SUITE (LK, excl #58 pedestrian) ===", flush=True)
suite_lk_no58, _ = eval_field_suite("LK_no58", lk_xy, Z_primary, K_primary, exclude_idx=(58,))

print("\n=== FIELD OFFSET SUITE (SB, all 63 frames) ===", flush=True)
suite_sb, full_sb = eval_field_suite("SB", sb_xy, Z_primary, K_primary)

print("\n=== K SENSITIVITY CHECK (f=200mm vs f=194mm) ===", flush=True)
suite_lk_200, _ = eval_field_suite("LK_K200", lk_xy, Z_200, K_200)

with open(os.path.join(OUT, "stage3_intrinsics.json"), "w", encoding="utf-8") as f:
    json.dump({
        "primary_selected": K_primary_name, "pitch_mm": round(pitch_mm, 6), "image_hw": [nr, nc],
        "n_frames": N, "n_stations": n_stations,
        "fronto_parallel_degeneracy_note": "Unconstrained cv2.calibrateCamera collapses to fx=2337 px (~97 mm) due to near-fronto-parallel boards (med tilt ~6 deg); anchoring f to physical 194-200 mm exposes strong radial pincushion k1=+3.00 +- 0.05 (station Z CV drops 13.5x from 0.878% to 0.065%).",
        "f194_nodist": {"reproj_rms_px": round(rms_nd, 4), "station_Z_CV_mean_max_pct": list(cv_nd)},
        "f194_k1opt": info_194, "f200_k1opt": info_200,
    }, f, indent=2, ensure_ascii=False)

with open(os.path.join(OUT, "stage4_coef_and_field.json"), "w", encoding="utf-8") as f:
    json.dump({
        "primary_K": K_primary_name,
        "direct_curves_LK": direct_lk, "direct_curves_SB": direct_sb,
        "field_suite_LK": suite_lk, "field_suite_LK_no58": suite_lk_no58,
        "field_suite_SB": suite_sb, "field_suite_LK_K200": suite_lk_200,
    }, f, indent=2, ensure_ascii=False)

valid_models = [
    m for m in ("poly1_xy", "poly2_x_lin_y", "poly2_xy", "bilinear_4x2_band", "bilinear_5x2_band")
    if m in suite_lk and suite_lk[m].get("LOO", {}).get("ok") and (suite_lk[m]["full_diag"]["cond"] or 1e9) < 150
]
best_m = min(valid_models, key=lambda m: suite_lk[m]["LOO"]["depth_rel_MAE_pct"])
print(f"\nBEST_FIELD_MODEL (LK): {best_m} -> LOO rel MAE = {suite_lk[best_m]['LOO']['depth_rel_MAE_pct']}% | elapsed={time.time()-t0_all:.1f}s", flush=True)

beta_best, ws_best, fr_best, qs_best, bs_best = full_lk[best_m]
beta_curv, _, _, qs_curv, bs_curv = full_lk["curve_only"]
np.savez_compressed(
    os.path.join(OUT, "calib_200mm_cross5x5_bundle.npz"),
    K=K_primary, D=D_primary, image_hw=np.array([nr, nc]), uv_all=UV_ALL,
    curve_only_A_px_m=beta_curv[0], curve_only_C_px=beta_curv[1],
    best_field_model=np.array(best_m), best_field_beta=beta_best,
    Z_pnp_mm=Z_primary,
)

# ============================================================================
# PLOTS: Stage 3 & Stage 4 QA
# ============================================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
ax0 = axes[0]
ax0.plot(k1_grid, k1_scan_rms, "o-", color="#2563eb", lw=1.8, label="Reproj RMS (px)")
ax0.set(xlabel="Radial distortion k1 (f=194 mm)", ylabel="Reprojection RMS (px)", title="Stage 3: k1 Identifiability (RMS & Station Z Flatness)")
ax0.grid(alpha=0.25)
ax0_r = ax0.twinx()
ax0_r.plot(k1_grid, k1_scan_cv, "s--", color="#ea580c", lw=1.8, label="Station Z CV (%)")
ax0_r.set_ylabel("Within-station PnP Z CV (%)", color="#ea580c")
ax0.axvline(info_194["k1"], color="#059669", ls=":", lw=1.5)
lines1, lab1 = ax0.get_legend_handles_labels()
lines2, lab2 = ax0_r.get_legend_handles_labels()
ax0.legend(lines1 + lines2, lab1 + lab2, loc="upper right", fontsize=8)

for st in range(n_stations):
    idx = np.where(station_id == st)[0]
    if len(idx) < 3:
        continue
    cxs = [sb_xy[i, 4, :, 0].mean() for i in idx]
    z_nd_m = Z_nd[idx].mean(axis=1) / 1000.0
    z_194_m = Z_primary[idx].mean(axis=1) / 1000.0
    if st in (1, 5, 7, 8, 12):
        axes[1].plot(cxs, 100 * (z_nd_m - np.median(z_nd_m)) / np.median(z_nd_m), "o--", ms=4, alpha=0.5, color="#ef4444")
        axes[1].plot(cxs, 100 * (z_194_m - np.median(z_194_m)) / np.median(z_194_m), "s-", ms=4, alpha=0.85, color="#2563eb")
axes[1].plot([], [], "o--", color="#ef4444", label=f"k1=0 (mean CV={cv_nd[0]:.3f}%)")
axes[1].plot([], [], "s-", color="#2563eb", label=f"k1={info_194['k1']:.2f} (mean CV={info_194['station_Z_CV_mean_max_pct'][0]:.3f}%)")
axes[1].axhline(0, color="gray", lw=0.8)
axes[1].set(xlabel="Board horizontal position cx (px)", ylabel="Within-station PnP Z deviation (%)", title="Within-Station Depth Flatness (13.5x Drop)")
axes[1].grid(alpha=0.25); axes[1].legend(fontsize=8)

axes[2].plot(pve_nd, "o-", ms=3.5, lw=1.0, color="#ef4444", label=f"k1=0 (RMS={rms_nd:.4f} px)")
axes[2].plot(pve_194, "s-", ms=3.5, lw=1.0, color="#2563eb", label=f"k1={info_194['k1']:.2f} (RMS={info_194['reproj_rms_px']:.4f} px)")
axes[2].set(xlabel="Frame index (0..62)", ylabel="Center-view reprojection RMS (px)", title=f"Per-Frame Reprojection (edge pincushion +{info_194['edge_pincushion_px']:.1f} px)")
axes[2].grid(alpha=0.25); axes[2].legend(fontsize=8)
fig.savefig(os.path.join(OUT, "stage3_intrinsics_qa.png"), dpi=160)
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(14, 10.5), constrained_layout=True)
inv_z_f, d_raw_f, d_corr_f, cx_f = [], [], [], []
A_b, C_b = beta_best[0], beta_best[1]
nn_b, bfn_b = make_basis_fn(best_m)
fb_arr = beta_best[2:].reshape(8, 2, nn_b)
for k, f in enumerate(fr_best):
    inv_z_f.append(float(np.mean(1000.0 / f["Z"])))
    cx_f.append(float(f["center"][:, 0].mean()))
    d_r = np.einsum("vnc,vc->vn", f["delta"], UV) / NORM2[:, None]
    d_raw_f.append(float(np.median(d_r.mean(axis=0))))
    off = np.einsum("vni,vci->vnc", ws_best[k], fb_arr)
    d_c = np.einsum("vnc,vc->vn", f["delta"] - off, UV) / NORM2[:, None]
    d_corr_f.append(float(np.median(d_c.mean(axis=0))))

inv_z_f = np.array(inv_z_f)
d_raw_f = np.array(d_raw_f)
d_corr_f = np.array(d_corr_f)
cx_f = np.array(cx_f)
r2_raw = float(np.corrcoef(inv_z_f, d_raw_f)[0, 1]**2)
r2_cor = float(np.corrcoef(inv_z_f, d_corr_f)[0, 1]**2)

axes[0, 0].scatter(inv_z_f, d_raw_f, s=26, color="#94a3b8", alpha=0.75, label=f"No field (R2={r2_raw:.4f})")
axes[0, 0].scatter(inv_z_f, d_corr_f, s=30, c=cx_f, cmap="coolwarm", edgecolor="k", lw=0.4, label=f"+ {best_m} (R2={r2_cor:.5f})")
xx = np.linspace(0.0, inv_z_f.max() * 1.05, 100)
axes[0, 0].plot(xx, A_b * xx + C_b, "k--", lw=1.4, label=f"d = {A_b:.2f}/Z_m {C_b:+.4f} (Z0={-A_b / C_b:.1f}m)")
axes[0, 0].axhline(0, color="gray", lw=0.7, ls=":")
axes[0, 0].set(xlabel="PnP inverse depth 1/Z (1/m)", ylabel="Normalized disparity (px/step)", title="Before vs After Field Offset (color = horizontal cx)")
axes[0, 0].grid(alpha=0.25); axes[0, 0].legend(fontsize=8)


def get_loo_preds(mname):
    beta_f, ws_, fr_, qs_, bs_ = full_lk[mname]
    nn_, _ = make_basis_fn(mname)
    npar_ = len(beta_f)
    Q_t = sum(qs_)
    B_t = sum(bs_)
    ids = np.arange(npar_) if nn_ == 0 else np.r_[0, np.arange(2, npar_)]
    z_tr, z_pr = [], []
    for k in range(len(fr_)):
        Q = Q_t - qs_[k]
        B = B_t - bs_[k]
        qq = Q[np.ix_(ids, ids)]
        bb = B[ids]
        sc_ = np.sqrt(np.diag(qq))
        sol = linalg.solve(qq / sc_[:, None] / sc_[None, :], bb / sc_, assume_a="pos") / sc_
        beta = np.zeros(npar_)
        beta[ids] = sol
        f = fr_[k]
        off = np.einsum("vni,vci->vnc", ws_[k], beta[2:].reshape(8, 2, nn_)) if nn_ > 0 else 0.0
        d_bar = (np.einsum("vnc,vc->vn", f["delta"] - off, UV) / NORM2[:, None]).mean(axis=0)
        zp = 1.0 / ((d_bar - beta[1]) / beta[0])
        z_tr.append(float(np.mean(f["Z"]) / 1000.0))
        z_pr.append(float(np.median(zp)))
    return np.array(z_tr), np.array(z_pr)


zt_c, zp_c = get_loo_preds("curve_only")
zt_b, zp_b = get_loo_preds(best_m)
axes[0, 1].scatter(zt_c, zp_c, s=26, color="#94a3b8", alpha=0.75, label=f"No field (LOO MAE={suite_lk['curve_only']['LOO']['depth_MAE_m']:.2f}m / {suite_lk['curve_only']['LOO']['depth_rel_MAE_pct']:.1f}%)")
axes[0, 1].scatter(zt_b, zp_b, s=30, color="#2563eb", alpha=0.9, label=f"+ {best_m} (LOO MAE={suite_lk[best_m]['LOO']['depth_MAE_m']:.2f}m / {suite_lk[best_m]['LOO']['depth_rel_MAE_pct']:.2f}%)")
axes[0, 1].plot([15, 50], [15, 50], "k--", lw=1.2)
axes[0, 1].set(xlim=(16, 49), ylim=(14, 54), xlabel="PnP reference depth Z (m)", ylabel="LOO Light-Field predicted depth Z (m)", title="Whole-Frame LOO Depth Prediction (18-46 m)")
axes[0, 1].grid(alpha=0.25); axes[0, 1].legend(fontsize=8)

gy, gx = np.mgrid[100:386:4, 10:nc - 10:4]
gxy = np.stack([gx, gy], axis=-1).astype(np.float64)
gw = bfn_b(gxy)
gf = np.einsum("hwi,vci->vhwc", gw, fb_arr)
gf_along = np.mean(np.einsum("vhwc,vc->vhw", gf, UV) / NORM2[:, None, None], axis=0)
im_f = axes[1, 0].imshow(gf_along, cmap="RdBu_r", extent=[10, nc - 10, 386, 100], aspect="auto")
plt.colorbar(im_f, ax=axes[1, 0], fraction=0.046, label="Mean F_along (px/step)")
axes[1, 0].set(xlabel="x (view px)", ylabel="y (view px, observed band)", title=f"Fitted Spatial Field Offset ({best_m}, range=[{gf_along.min():+.3f}, {gf_along.max():+.3f}] px/step)")

m_plot = [m for m in ("curve_only", "view_const", "poly1_xy", "poly2_x_lin_y", "poly2_xy", "bilinear_4x2_band", "bilinear_5x2_band") if suite_lk[m].get("LOO", {}).get("ok")]
xp = np.arange(len(m_plot))
w_b = 0.26
y_loo = [suite_lk[m]["LOO"]["depth_rel_MAE_pct"] for m in m_plot]
y_near = [suite_lk[m]["near_20pct_holdout"].get("depth_rel_MAE_pct", np.nan) for m in m_plot]
y_far = [suite_lk[m]["far_20pct_holdout"].get("depth_rel_MAE_pct", np.nan) for m in m_plot]
axes[1, 1].bar(xp - w_b, y_loo, width=w_b, color="#2563eb", label="63-fold LOO")
axes[1, 1].bar(xp, y_near, width=w_b, color="#059669", label="Near-20% holdout")
axes[1, 1].bar(xp + w_b, y_far, width=w_b, color="#ea580c", label="Far-20% holdout")
for idx_m, v in enumerate(y_loo):
    axes[1, 1].text(idx_m - w_b, v + 0.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
axes[1, 1].set_xticks(xp); axes[1, 1].set_xticklabels(m_plot, rotation=28, ha="right", fontsize=8)
axes[1, 1].set(ylabel="Relative depth MAE (% of Z)", title="Field Model Identifiability & Holdout Comparison (LK)")
axes[1, 1].grid(axis="y", alpha=0.25); axes[1, 1].legend(fontsize=8)

fig.suptitle("Stage 4: 200mm (z=35150, f=32344) Cross 5x5 Coef & Field Offset Calibration")
fig.savefig(os.path.join(OUT, "stage4_coef_and_field_qa.png"), dpi=160)
plt.close(fig)
print(f"ALL_DONE in {time.time() - t0_all:.1f}s", flush=True)
